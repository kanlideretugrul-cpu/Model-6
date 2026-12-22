import io, json, zipfile, unicodedata
from pathlib import PurePosixPath
import pandas as pd
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
from engine import Engine, MODEL, LABELS, REJECT, pixel_hash, normalize_label, parse_optional_width, norm
from crack_engine import CrackEngine
from yolo_engine import detect_damage
from auto_rules import assess
from model5_ab import advise, estimate
from yolo_engine import NAMES as DAMAGE
from aruco_scale import analyze_card
from pathlib import Path
from building_ui import show_building
import review_ui
import project_storage as storage
from dashboard_ui import apply_theme, page_intro, result_card, grade_chart, step_label, accuracy_chart, grade_legend, confusion_heatmap

st.set_page_config(page_title='C491 / Hasar tespiti', page_icon='🏗️', layout='wide')
apply_theme()
NAMES={**{c:f'{c} sınıfı' for c in LABELS[:-1]},'O':'O — Hasarsız (görsel tahmin)',REJECT:'Değerlendirilemez'}
EXT={'.jpg','.jpeg','.png','.bmp','.webp','.tiff','.tif'}
MAX_BYTES=15*1024*1024
@st.cache_resource(show_spinner='Eğitilmiş model ve CNN ağırlıkları yükleniyor…')
def get_engine(): return Engine()
@st.cache_resource(show_spinner='SDNET ve DeepCrack ağırlıkları yükleniyor…')
def get_cracks(): return CrackEngine()
@st.cache_data
def known_hashes():
    d=pd.read_csv(MODEL/'known_hashes.csv',dtype=str)
    result=dict(zip(d.image_hash,d.split))
    for path in [MODEL/'sdnet/split_manifest.csv',MODEL/'deepcrack/train_manifest.csv',MODEL/'deepcrack/val_manifest.csv']:
        frame=pd.read_csv(path,dtype=str)
        for h in frame.loc[frame.split.isin(['train','val','valid']),'sha256']:
            result[h]='train'
    return result
def report(name): return json.loads((MODEL/'reports'/name).read_text())
def percent(x): return '—' if x is None else f'%{100*x:.2f}'
def csv_bytes(d): return d.to_csv(index=False).encode('utf-8-sig')
def filekey(s): return unicodedata.normalize('NFC',str(s).replace('\\','/').split('/')[-1]).strip().casefold()
def width_widget(key):
    return st.text_input('Ölçülmüş deprem kaynaklı beton çatlağı genişliği (mm) — opsiyonel',key=key,placeholder='Örn. 1,2 veya boş bırak',help='En geniş doğrulanmış taşıyıcı beton çatlağı. Sıva, rötre veya nedeni bilinmeyen çatlak için boş bırak.')
def read_image(data):
    if len(data)>MAX_BYTES: raise ValueError('Tek fotoğraf en fazla 15 MB olabilir.')
    return pixel_hash(data)

def evaluate(data,actual,width,name,seen,scale=None,confirmed=False,run_cracks=True):
    h=read_image(data); split=known_hashes().get(h,'yeni / eşleşmedi')
    if split in ('train','valid','val','excluded'): raise ValueError(f'Eğitim/doğrulama verisinde mevcut ({split}); teste alınmadı.')
    if h in seen: raise ValueError('Aynı piksel içeriği daha önce test edildi.')
    d=analyze(data,width,False)
    return dict(foto_id=name,gercek=actual,image_hash=h,veri_kokeni=split,**d)

def analyze(data,width,visuals=True):
    rows,boxes=detect_damage(data)
    only_crack={row['class'] for row in rows}=={'concrete_crack'}
    base=get_engine().predict(data,None,include_mobile=True,compare_ab=only_crack and width is None)
    result=assess(base['ham_tahmin'],rows,width,
        lambda:analyze_card(get_cracks(),data,'Sağ'),
        lambda:get_cracks().analyze(data,None,visuals=visuals), votes=base["oylar"],ab_votes=base.get("ab_votes",()))
    result.update(advise(result,rows,lambda:estimate(base['_mobile'])))
    lead=result['oncelikli_etiket']
    result['oncelikli_bulgu']=DAMAGE.get(lead,lead) if lead else ''
    result['karar_surumu']='6.2-YOLO'
    if lead and base['ham_tahmin'] in ('C','D') and result['nihai_sinif'] in ('A','B','C') and 'OABCD'.index(base['ham_tahmin'])>'OABCD'.index(result['nihai_sinif']):
        result['kontrol']=True
        result['gerekce']+=' Görsel model daha ağır hasar öngörüyor. Ek hasarı sahada kontrol edin.'
    result.update(model3_tahmin=result['nihai_sinif'],yolo_bulgular=', '.join(
        f"{DAMAGE.get(d['class'],d['class'])} %{100*d['confidence']:.1f}" for d in rows))
    if visuals:
        result['_boxes']=boxes if rows else None
    else:result.pop('_detail',None)
    return result

def result_table(rows):
    if not rows:
        st.info('Yeni testlerin sonuçları burada ayrı gösterilir. Üstteki geliştirme sonucu sabit kalır.')
        return
    d=pd.DataFrame(rows)
    structural=d[d.gercek.isin(['O','A','B','C','D'])].copy()
    if len(d) and "model3_tahmin" in d:
        plaster=d[d.gercek.eq(REJECT)]
        if len(plaster):
            st.caption(f"Sıva / kapsam dışı referanslar • {plaster.model3_tahmin.isna().sum()} / {len(plaster)} örneğe yapısal sınıf atanmadı.")
    valid=structural[structural.model3_tahmin.notna()] if 'model3_tahmin' in structural else structural.iloc[0:0]
    correct=int(valid.gercek.eq(valid.model3_tahmin).sum()) if len(valid) else 0
    st.subheader('Bu oturumun test sonuçları')
    if len(structural):
        result_card('Model 6.2 · Oturum doğruluğu',f'%{100*correct/len(structural):.2f}',None,f'{correct} / {len(structural)} doğru tahmin')
        a,b,c=st.columns(3)
        a.metric('Test fotoğrafı',len(structural))
        b.metric('Doğru tahmin',correct)
        c.metric('Yanlış / sonuç yok',len(structural)-correct)
        accuracy_chart(correct,len(structural))
        st.caption(f'{correct}/{len(structural)} doğru. Yapısal sınıf verilmeyen yapısal örnekler yanlış sayılır. Atlanan dosyalar ve kapsam dışı referanslar hariçtir.')
    else:st.info('O/A/B/C/D etiketli test fotoğrafı yok.')
    st.caption('Bu oturumun test oranıdır. YOLO eğitim geçmişi ve bina bazında bağımsızlık doğrulanmadı; bağımsız saha başarısı değildir.')
    if "model5_durum" in structural:
        ab=structural.model5_durum
        st.caption(f"Model 5 • {(ab=='uyumlu').sum()} uyum, {(ab=='uyuşmazlık').sum()} uyuşmazlık, {(ab=='kapsam dışı').sum()} kapsam dışı. Başarı oranı ana tahminlerden hesaplanır.")
    with st.expander('Ayrıntılı test raporu'):
        if len(structural):
            st.write('Yapısal sınıf verilen örnek sayısı:',len(valid))
            all_pred=structural.model3_tahmin.fillna(REJECT)
            st.write('Makro F1 (tüm yapısal örnekler)',percent(f1_score(structural.gercek,all_pred,labels=['O','A','B','C','D'],average='macro',zero_division=0)))
            matrix=pd.DataFrame(confusion_matrix(structural.gercek,all_pred,labels=LABELS),index=LABELS,columns=LABELS)
            st.markdown("**Confusion Matrix — sınıflandırma matrisi**")
            confusion_heatmap(matrix)
            st.dataframe(matrix)
        st.dataframe(d.drop(columns='image_hash'),hide_index=True)
    st.download_button('Test sonuçlarını indir (CSV)',csv_bytes(d),'CE491_Model6_2_test.csv','text/csv',key='download_results')


def yes(v):
    return norm(v) in ('evet','yes','true','1','1_0','onayli')
def load_labels(upload):
    data=io.BytesIO(upload.getvalue())
    if upload.name.lower().endswith('.xlsx'):
        book=pd.ExcelFile(data);df=pd.read_excel(book,sheet_name='Veriler' if 'Veriler' in book.sheet_names else 0,dtype=object)
    else:df=pd.read_csv(data,sep=None,engine='python',dtype=object,encoding='utf-8-sig')
    aliases={'photo_id':'foto_id','foto_adi':'foto_id','fotograf_adi':'foto_id','fotograf':'foto_id','filename':'foto_id','image':'foto_id','damage_class':'hasar_sinifi','class':'hasar_sinifi','sinif':'hasar_sinifi','gercek':'hasar_sinifi','catlak_genisligi':'catlak_genisligi_mm','crack_width_mm':'catlak_genisligi_mm','reference_mm':'referans_mm','reference_px':'referans_px'}
    df.columns=[aliases.get(norm(c),norm(c)) for c in df.columns]
    if df.columns.duplicated().any() or not {'foto_id','hasar_sinifi'}<=set(df):raise ValueError('Excel başlıkları foto_id, hasar_sinifi olmalı.')
    labels={};conflicts=set();errors=[]
    for _,r in df.iterrows():
        if pd.isna(r.foto_id) or pd.isna(r.hasar_sinifi):continue
        k=filekey(r.foto_id)
        try:
            pair=(normalize_label(r.hasar_sinifi),parse_optional_width(r.get('catlak_genisligi_mm')),None,False)
        except Exception as e:errors.append(f'{r.foto_id}: {e}');conflicts.add(k);continue
        if k in labels and labels[k]!=pair:conflicts.add(k);errors.append(f'{r.foto_id}: çelişkili etiket veya ölçüm.')
        labels[k]=pair
    for k in conflicts:labels.pop(k,None)
    return labels,errors
def zip_images(data):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        entries=[i for i in z.infolist() if not i.is_dir() and PurePosixPath(i.filename).suffix.lower() in EXT and '__MACOSX' not in i.filename]
        if len(entries)>300 or sum(i.file_size for i in entries)>250*1024*1024: raise ValueError('Bir test paketi en fazla 300 fotoğraf ve açılmış 250 MB olabilir. Küçük partilere ayırın.')
        for i in entries:
            if i.file_size>MAX_BYTES: yield i.filename,None; continue
            yield i.filename,z.read(i)


def show_reference_score():
    # Model 6.2, sabit geliştirme kümesi. Satırlar gerçek etiket, sütunlar nihai tahmin.
    grades = list("OABCD")
    matrix = pd.DataFrame([[13, 0, 1, 0, 0], [0, 19, 0, 0, 0], [0, 0, 17, 2, 4], [0, 1, 1, 17, 4], [0, 0, 0, 1, 19]], index=grades, columns=grades)
    total = int(matrix.to_numpy().sum())
    hits = int(np.trace(matrix.to_numpy()))
    score = f"%{100 * hits / total:.2f}".replace(".", ",")
    result_card("Eski karar kuralları · Eleman sınıflandırma doğruluğu", score, None,
                f"Geliştirme kümesi · {total} fotoğrafta {hits} doğru, {total-hits} yanlış · Varsa manuel çatlak genişliğiyle")
    st.caption("Bu sonuç sabit bir iç değerlendirmeye aittir. Bazı fotoğraflar YOLO eğitiminde de kullanıldı. Bağımsız saha doğruluğu ölçülmedi.")
    with st.expander("Hesaplama ve sınıf dağılımı"):
        st.write(f"Doğruluk = {hits} doğru tahmin / {total} yapısal fotoğraf × 100 = {score}. Her fotoğraf bir kez sayıldı.")
        st.write("113 fotoğrafın 14’ü sıva çatlağı olduğu için kapsam dışında kaldı. 45 fotoğrafta kayıtlı çatlak genişliği sağlandı. Kalan 54 fotoğraf yalnızca görüntüyle değerlendirildi.")
        st.caption("Karşılaştırma için aynı 99 fotoğrafın tamamında manuel genişlik boş bırakıldığında 74 tahmin doğruydu (%74,75).")
        table = matrix.copy()
        table["Doğru"] = np.diag(matrix)
        table["Toplam"] = matrix.sum(axis=1)
        st.markdown("**Satırlar gerçek sınıfı, O–D sütunları modelin tahminini gösterir.**")
        st.dataframe(table.rename_axis("Gerçek"), use_container_width=True)
        st.download_button("Sınıf tablosunu indir (CSV)",csv_bytes(table.rename_axis("Gerçek").reset_index()),"CE491_62_sinif_tablosu.csv","text/csv",key="ref62_csv")

def show_original_reports():
    st.subheader('Eğitim raporları — farklı görevler')
    for folder,name,metrics in [
      (MODEL/'reports','Model 1B: hasar sınıflandırması',[('Accuracy','accuracy'),('Macro F1','macro_f1'),('Balanced Accuracy','balanced_accuracy')]),
      (MODEL/'sdnet','SDNET2018: çatlak var/yok',[('Accuracy','accuracy'),('Macro F1','macro_f1'),('Çatlak Recall','crack_recall')]),
      (MODEL/'deepcrack','DeepCrack: piksel segmentasyonu',[('Dice','dice'),('IoU','iou'),('Recall','recall'),('Pixel Accuracy','pixel_accuracy')])]:
        st.markdown('**'+name+'**')
        fname='test_selected_metrics.json' if folder.name=='reports' else 'test_metrics.json'
        try:
            m=json.loads((folder/fname).read_text());cols=st.columns(len(metrics))
            for c,(label,key) in zip(cols,metrics):c.metric(label,percent(m.get(key)))
            with st.expander(name+' — özgün test raporu'):
                cm=folder/('test_selected_confusion_matrix.csv' if folder.name=='reports' else 'test_confusion_matrix.csv')
                if cm.is_file():st.dataframe(pd.read_csv(cm,index_col=0),use_container_width=True)
                else:st.warning('Matris dosyası bulunamadı; test sayfası çalışmaya devam eder.')
                st.json(m)
        except (OSError,ValueError) as e:st.warning(f'Rapor okunamadı: {e}')
    st.info('Her modül farklı bir görevi ölçer. Genel doğruluk, eleman başına verilen son sınıfın gerçek etiketle karşılaştırılmasından hesaplanır.')
def show_cracks(c):
    if not c:return
    a,b=st.columns(2)
    a.metric('SDNET çatlak aday yamaları',f"{c['sdnet_pozitif_yama']} / {c['sdnet_yama_sayisi']}")
    b.metric('Segmentasyon çatlak aday piksel oranı',percent(c['maske_piksel_orani']))
    st.caption('SDNET ve segmentasyon bağımsız çalışır. Negatif sonuç hasarsızlığı kanıtlamaz. Skorlar kalibre edilmiş olasılık değildir.')
    if c['sdnet_catlak_adayi']!=c['segment_catlak_adayi']:st.warning('İki çatlak modülü arasında uyuşmazlık var; görsel kontrol gerekli.')
    if '_overlay' in c:
        a,b=st.columns(2);a.image(c['_overlay'],caption='Segmentasyon maskesi – kırmızı aday bölgeler',width=300)
        b.image(c['_mask'],caption='Tahmin edilen piksel maskesi',width=300)
    st.caption(f"Orijinal: {c['orijinal_boyut']} · İşlenen: {c['analiz_boyutu']}")
    if c['yeniden_boyutlandirildi']:st.warning('Bellek sınırı nedeniyle görüntü küçültüldü. Bu analizde mm ölçümü kapalı. Ölçüm için en uzun kenarı en fazla 1600 piksel olan orijinal yakın çekim/kırpılmış fotoğraf kullan; referansı aynı görüntüden ölç.')
    if c.get("yontem")=="subpixel":
        st.caption("DeepCrack maskesi çatlağın konumunu gösterir. Genişlik düzeltilmiş fotoğraftaki parlaklık geçişlerinden hesaplanır.")
        return
    table=pd.DataFrame({'Ölçüm' :['Medyan','P95','Maksimum'],'px':[c['median_px'],c['p95_px'],c['max_px']],'mm (deneysel)':[c['median_mm'],c['p95_mm'],c['max_mm']]})
    st.dataframe(table.round(3),hide_index=True,use_container_width=True)
    if 'aruco_id' in c:return
    if c['otomatik_aday_mm'] is None:st.info('Otomatik genişlik sınıf kontrolüne uygun bulunmadı: ölçek, çözünürlük, maske veya örnek sayısı yetersiz olabilir.')
    else:st.caption('Maksimum maske genişliği deneysel adaydır; sıva çatlağı, birleşimler veya maske hataları sonucu büyütebilir. Fiziksel ölçümle doğrulanmalıdır.')

st.sidebar.markdown('''<div class="ce-brand"><strong style="font-size:1.42rem;letter-spacing:-.025em;line-height:1.25">C491 / Hasar tespiti</strong><small>MODEL 6.2 · YOLO ÖNCELİKLİ · ARAŞTIRMA PROTOTİPİ</small></div>''',unsafe_allow_html=True)
st.sidebar.caption('Deprem sonrası hasar değerlendirme')
DEPOT_READY=storage.gate()
# Sidebar navigation: native buttons, with session-persistent selection.
st.markdown("""<style>
[data-testid="stSidebar"] [data-testid="stButton"] button {
    width:100%; min-height:2.55rem; padding:.55rem .8rem;
    justify-content:flex-start; text-align:left;
    border:1px solid transparent; border-radius:7px;
    background:transparent; color:#e6edf6; box-shadow:none;
}
[data-testid="stSidebar"] [data-testid="stButton"] button p {
    color:#e6edf6; font-weight:500; text-align:left; margin:0;
}
[data-testid="stSidebar"] [data-testid="stButton"] button:hover {
    background:#263e55; border-color:#405b75; color:white;
}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"],
[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"] {
    background:#36536e; border-color:#456783; color:white;
}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] p,
[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"] p {
    font-weight:650; color:white;
}
[data-testid="stSidebar"] [data-testid="stButton"] button:focus-visible {
    outline:2px solid #8dc8fa; outline-offset:2px;
}
</style>""",unsafe_allow_html=True)
MENU_PAGES = {
    "1": ("▣  Eleman hasarı", "1. Eleman hasar sınıfı"),
    "2": ("▥  Doğruluk oranı", "2. Doğruluk oranı"),
    "3": ("▤  Bina hasarı", "3. Bina hasar sınıfı"),
}
if st.session_state.get("ce491_nav_page") not in MENU_PAGES:
    st.session_state["ce491_nav_page"] = "1"

def select_nav_page(key):
    st.session_state["ce491_nav_page"] = key

st.sidebar.markdown("**İşlem seç**")
for nav_key, (nav_label, _) in MENU_PAGES.items():
    st.sidebar.button(
        nav_label, key=f"ce491_nav_{nav_key}",
        type="primary" if st.session_state["ce491_nav_page"] == nav_key else "secondary",
        use_container_width=True,
        on_click=select_nav_page, args=(nav_key,)
    )
page = MENU_PAGES[st.session_state["ce491_nav_page"]][1]
st.sidebar.divider()
st.sidebar.markdown('**SİSTEM**')
if DEPOT_READY:review_ui.diagnostics()
st.sidebar.caption('Ortak depo: '+('Ayarlar mevcut' if DEPOT_READY else 'Kapalı'))
st.sidebar.caption('MRDenseNet · SDNET · DeepCrack · YOLO11s · Model 5 (A–B)')
st.sidebar.caption('Gebze Teknik Üniversitesi · İnşaat Mühendisliği')
page_intro(page[0])
def show_analysis(img,token,w,h,r):
    g=r['nihai_sinif']
    title=f"Hasar Sınıfı: {g}" if g else "Sıva çatlağı olasılığı"
    result_card("Model 6.2 · ön tahmin" if r["kontrol"] else "Model 6.2 · araştırma tahmini",title,g,r["gerekce"])
    st.caption(f"Karar kaynağı • {r['kaynak']}   |   Çatlak analizi • {r['catlak_analizi']}")
    if r.get("oncelikli_bulgu"):
        st.write(f"**Öncelikli YOLO bulgusu** · {r['oncelikli_bulgu']} · %{100*r['oncelikli_skor']:.1f}")
        if r["oncelikli_skor"]<.50:
            st.warning("Düşük tespit skoru. Bulguyu yerinde kontrol edin. Skor hasarın şiddetini göstermez.")
    if g=="O":
        st.caption("O görsel ön tahmindir. Yapının güvenli olduğu anlamına gelmez.")
    status=r["model5_durum"]
    if status=="uyumlu":
        st.info(f"Model 5 • A–B karşılaştırması da {g} yönünde. Bu ek tahmin fiziksel ölçüm sağlamaz.")
    elif status=="uyuşmazlık":
        st.warning(f"Model 5 • {r['model5_ab']} yönünde. Ana tahmin {g} olarak korundu. Çatlak genişliğini fiziksel olarak kontrol edin.")
    elif status=="kapsam dışı":
        st.caption("Model 5 • Tahmin A–B aralığının dışında. Sınıfa katkı yapılmadı.")
    elif status=="kullanılamadı":
        st.warning("Model 5 yüklenemedi. Ana tahmin korundu. model5_width.npz dosyasını kontrol edin.")
    if r.get("kullanilan_mm"):st.metric("Genişlik",f"{r['kullanilan_mm']:.3f} mm")
    if r.get("kart_uyari"):st.info(r["kart_uyari"])
    if r.get("_boxes") is not None:
        st.write(r['yolo_bulgular'])
        st.image(r["_boxes"],width=400)
    c=r.get("_detail")
    if c:
        if "_preview" in c:
            st.image(c["_preview"],width=420,caption="Yeşil çerçeve ölçüm alanını gösterir.")
            st.caption(f"MRDenseNet görsel tahmini • {r['ham_tahmin']}   |   Kartlı görüntü görsel tahmini etkileyebilir.")
            if r.get("kenar_mm") is not None:
                if not r.get("kullanilan_mm"):
                    st.metric("Deneysel genişlik • doğrulama bekliyor",f"{r['kenar_mm']:.3f} mm")
                st.caption(f"{r['kesit_sayisi']} kesit • En geniş bölgede beş komşu kesitin medyanı. Turkuaz halka ölçüm yerini gösterir.")
        with st.expander("Çatlak maskesi ve ölçümler",expanded=not g):show_cracks(c)
    export={k:v for k,v in r.items() if not k.startswith("_")}
    export.update(foto_id=img.name,model_version="Model6_2")
    if r["kontrol"]:
        st.warning("Saha doğrulaması gerekli. Bina hesabına yalnız doğruladığınız sınıf katılır.")
    st.download_button("Analizi indir (CSV)",csv_bytes(pd.DataFrame([export])),"CE491_Model6_2.csv","text/csv")

def batch_panel(photos, sid):
    st.caption("Her fotoğraf ayrı değerlendirilir. Aynı elemanın farklı açıları tek bir sınıfta birleştirilmez. Gerçek sınıf veya Excel gerekmez.")
    jobs = []
    with st.expander("Fotoğraf başına çatlak genişliği (isteğe bağlı)", expanded=False):
        st.caption("Yalnızca ölçülmüş taşıyıcı beton çatlağını mm olarak girin. Bilinmiyorsa boş bırakın.")
        for i, photo in enumerate(photos, 1):
            key = f"{sid}_{photo.file_id}"
            value = st.text_input(f"{i} · {photo.name} (mm)", key="width_"+key, placeholder="Örn. 0,3")
            jobs.append((key, value.strip()))
    signature = tuple(jobs)
    if st.button(f"{len(photos)} fotoğrafı analiz et", type="primary"):
        st.session_state.pop("multi_result", None)
        progress = st.progress(0)
        results = []
        archive_state=review_ui.archive(photos,read_image) if DEPOT_READY else None
        for i, (photo, (_, value)) in enumerate(zip(photos,jobs), 1):
            progress.progress((i-1)/len(photos), text=f"{i} / {len(photos)} · {photo.name}")
            try:
                data = photo.getvalue()
                h = read_image(data)
                width = parse_optional_width(value)
                if value and (not width or not np.isfinite(width) or width <= 0):
                    raise ValueError("Pozitif bir genişlik girin veya boş bırakın.")
                r = analyze(data, width)
                # Only compress display copies after inference to limit session memory.
                detail = r.get("_detail") or {}
                for field in ("_preview", "_overlay", "_mask"):
                    if isinstance(detail.get(field), np.ndarray):
                        picture = Image.fromarray(detail[field])
                        buf = io.BytesIO()
                        if field == "_mask":
                            picture.save(buf, format="PNG")
                        else:
                            picture.thumbnail((1000,1000))
                            picture.convert("RGB").save(buf, format="JPEG", quality=92)
                        detail[field] = buf.getvalue()
                results.append((h, r, None))
            except Exception as exc:
                results.append((None, None, str(exc) or "Dosya işlenemedi"))
        progress.empty()
        st.session_state["multi_result"] = (signature, results, archive_state)
    saved = st.session_state.get("multi_result")
    if not saved:
        return
    if saved[0] != signature:
        st.info("Dosyalar veya ölçümler değişti. Güncel sonuçlar için analizi tekrar başlatın.")
        return
    results = saved[1]
    archive_state=saved[2] if DEPOT_READY and len(saved)>2 else None
    review_ui.archive_status(photos,archive_state,read_image)
    step_label("02", "Toplu analiz sonuçları")
    rows, choices = [], {}
    for i, (photo, (_, value), (_, result, error)) in enumerate(zip(photos, jobs, results), 1):
        r = result or {}
        grade = r.get("nihai_sinif") or ("Hata" if error else "Sıva çatlağı olasılığı")
        if not error:
            choices[i] = f"{i} · {photo.name} — {grade}"
        name = photo.name
        if name.lstrip().startswith(("=", "+", "-", "@")):
            name = "'" + name
        rows.append({"Sıra":i, "Fotoğraf":name, "Hasar sınıfı":grade,
                     "Durum":"İşlenemedi" if error else "Saha kontrolü gerekli" if r["kontrol"] else "Araştırma tahmini",
                     "Girilen mm":value if not error else "", "Kullanılan mm":r.get("kullanilan_mm"),
                     "Öncelikli bulgu":r.get("oncelikli_bulgu",""), "Karar kaynağı":r.get("kaynak",""), "Çatlak analizi":r.get("catlak_analizi",""),
                     "Açıklama":error or r["gerekce"], "YOLO bulguları":r.get("yolo_bulgular","")})
    st.caption(f"{len(choices)} / {len(rows)} fotoğraf işlendi. Sonuçlar bina güvenliği kararı için kullanılamaz.")
    frame = pd.DataFrame(rows)
    st.dataframe(frame, hide_index=True, use_container_width=True)
    st.download_button("Tüm sonuçları indir (CSV)", csv_bytes(frame), "CE491_Toplu_Analiz.csv","text/csv")
    if not choices:
        return
    selected = st.selectbox("Ayrıntılarını görüntüle",list(choices),format_func=choices.get)
    idx = selected-1
    photo = photos[idx]
    token, w = jobs[idx]
    h, r, _ = results[idx]
    st.image(ImageOps.exif_transpose(Image.open(io.BytesIO(photo.getvalue()))),caption=photo.name,width=320)
    show_analysis(photo,token,w,h,r)
    review_ui.review(photos,results,archive_state)


if page.startswith('1'):
    if st.button('Yeni analiz / temizle'):
        st.session_state['single_id']=st.session_state.get('single_id',0)+1;st.session_state.pop('single_result',None);st.session_state.pop('multi_result',None);st.session_state.pop('one_archive',None);st.rerun()
    sid=st.session_state.get('single_id',0)
    if DEPOT_READY:
        st.info("Uygulamayı yalnızca erişimi kısıtlı bir ortamda kullanın. Analizi başlattığınızda tüm geçerli fotoğraflar Supabase özel arşivine yüklenir. Yalnız seçip doğruladığınız elemanlar bina hesabına eklenir.")
    else:
        st.caption("Ortak depo kapalı. Fotoğraflar Supabase’e kaydedilmiyor.")
    step_label('01','Görüntü ve ölçüm')
    source=st.radio("Fotoğraf kaynağı",["Dosya seç","Fotoğraf çek"],horizontal=True,key=f"source_{sid}")
    if source=="Dosya seç":
        photos=st.file_uploader("Eleman fotoğrafları",type=["jpg","jpeg","png","webp","bmp","tiff","tif"],accept_multiple_files=True,key=f"photo_{sid}",help="Bir veya birden fazla fotoğraf seçin. Fotoğraf başına en fazla 15 MB.")
    else:
        shot=st.camera_input("Fotoğraf çek",key=f"camera_{sid}")
        photos=[shot] if shot else []
    if len(photos)>1:
        batch_panel(photos,sid)
    else:
        img=photos[0] if photos else None
        photo_col,measure_col=st.columns([1,1])
        with photo_col:
            if img:
                try:
                    read_image(img.getvalue())
                    st.image(ImageOps.exif_transpose(Image.open(io.BytesIO(img.getvalue()))),caption=img.name,width=320)
                except Exception as e:st.error(str(e))
            else:st.caption('Tekli veya toplu analiz için bir ya da daha fazla fotoğraf ekleyin.')
        with measure_col:
            with st.container(border=True):
                token=str(sid)+"_"+(img.file_id if img else "empty")
                w=width_widget("width_"+token)
                st.caption("Yalnızca deprem kaynaklı taşıyıcı beton çatlağının ölçülmüş en geniş açıklığını girin. Bilinmiyorsa boş bırakın.")
                st.markdown("**Otomatik ölçüm için**")
                st.write("Siyah karesi 50 × 50 mm olan kartı çatlağın soluna, aynı düzleme koyun. ÜST oku yukarı baksın. Çatlak kartın sağındaki 50 × 50 mm alanda olmalı.")
                st.download_button("Referans kartı • PDF",Path(__file__).with_name("CE491_ArUco_50mm.pdf").read_bytes(),"CE491_ArUco_50mm.pdf","application/pdf")
        if st.button("Hasarı analiz et",type="primary",disabled=img is None):
            st.session_state.pop("single_result",None)
            if DEPOT_READY:
                st.session_state["one_archive"]=(token,w,review_ui.archive([img],read_image))
            try:
                data=img.getvalue()
                h=read_image(data)
                width=parse_optional_width(w)
                if w.strip() and not width:raise ValueError("Pozitif bir genişlik girin veya boş bırakın.")
                with st.spinner("Önce yapısal hasar kontrol ediliyor…"):
                    r=analyze(data,width)
                st.session_state["single_result"]=(token,w,h,r)
            except Exception as exc:st.error(f"Analiz tamamlanamadı. {exc}")
        saved_one=st.session_state.get("one_archive")
        archive_state=saved_one[2] if DEPOT_READY and img and saved_one and saved_one[:2]==(token,w) else None
        review_ui.archive_status([img],archive_state,read_image)
        result=st.session_state.get("single_result")
        if img and result and result[:2]==(token,w):
            _,_,h,r=result
            step_label("02","Hasar analizi")
            show_analysis(img,token,w,h,r)
            review_ui.review([img],[(h,r,None)],archive_state)
elif page.startswith('3'):
    if DEPOT_READY:
        try:show_building()
        except Exception as e:st.error(str(e))
    else:st.info('Bina kayıtları için ortak depo yapılandırması gerekir.')
else:
    st.info("YOLO öncelikli sürümün doğruluğu henüz ölçülmedi. Yeni testleri aşağıdan başlatabilirsiniz.")
    with st.expander("Önceki Model 6.2 · değişiklik öncesi sonuçlar"):
        show_reference_score()
    with st.expander('Özgün eğitim raporları — farklı görevler'):
        show_original_reports()
        st.write('YOLO11s 640 validation: mAP50 %25,70; mAP50–95 %13,70. Bunlar hasar sınıflandırma doğruluğu değildir.')
    step_label('01','Test verilerini yükle')
    st.caption('Gerçek sınıfı sen belirlersin. Tam piksel kopyaları eğitim/doğrulamadan dışlanır; aynı elemanın farklı fotoğrafları veya veri seti kırpımları otomatik belirlenemez.')
    if st.button('Test listesini sıfırla'):
        st.session_state['tests']=[];st.session_state['test_errors']=[];st.session_state['test_id']=st.session_state.get('test_id',0)+1;st.rerun()
    tid=st.session_state.get('test_id',0);rows=st.session_state.setdefault('tests',[]);errors=st.session_state.setdefault('test_errors',[])
    run_cracks=True
    method=st.radio('Test yöntemi',['Tek tek fotoğraf','Toplu fotoğraf + Excel/CSV'],horizontal=True)
    if method=='Tek tek fotoğraf':
        img=st.file_uploader('Test fotoğrafı',type=['jpg','jpeg','png','webp','bmp','tiff'],key=f'test_{tid}')
        actual=st.selectbox('Gerçek hasar sınıfı',LABELS,index=None,format_func=lambda x:NAMES[x],key=f'actual_{tid}')
        width=width_widget(f'test_width_{tid}')
        if st.button('Test et ve listeye ekle',type='primary',disabled=img is None or actual is None):
            try:
                rows.append(evaluate(img.getvalue(),actual,parse_optional_width(width),img.name,{r['image_hash'] for r in rows}))
            except Exception as e:st.error(str(e))
    else:
        fields=['foto_id','hasar_sinifi','catlak_genisligi_mm']
        st.download_button('Etiket şablonu (CSV)',csv_bytes(pd.DataFrame(columns=fields)),'CE491_Model6_2_etiket_sablonu.csv','text/csv')
        st.caption('İlk iki sütun zorunlu. Genişlik boşsa ArUco otomatik aranır. Manuel ölçümlerin yapısal beton çatlağına ait olduğundan emin ol.')
        table=st.file_uploader('Gerçek sınıflar (Excel veya CSV)',type=['xlsx','csv'],key=f'table_{tid}')
        uploads=st.file_uploader('Test fotoğrafları (tek ZIP veya çoklu fotoğraf)',type=['zip','jpg','jpeg','png','webp','bmp','tiff','tif'],accept_multiple_files=True,key=f'batch_{tid}')
        checked=st.checkbox('Excel’deki mevcut manuel genişlikler kontrol edildi.',key=f'bc_{tid}')
        if st.button('Toplu testi başlat',type='primary',disabled=not(table and uploads)):
            try:
                labs,issues=load_labels(table);errors.extend(issues)
                if any((w and w>0) or s is not None for _,w,s,_ in labs.values()) and not checked:raise ValueError('Ölçüm/referans doğrulamasını onayla.')
                if len(uploads)>300 or sum(u.size for u in uploads)>150*1024*1024:raise ValueError('En fazla 300 dosya ve 150 MB yükleyin.')
                if any(u.name.lower().endswith('.zip') for u in uploads) and len(uploads)!=1:raise ValueError('Tek ZIP yükleyin.')
                items=zip_images(uploads[0].getvalue()) if uploads[0].name.lower().endswith('.zip') else ((u.name,u.getvalue()) for u in uploads)
                files=list(items);names=[filekey(n) for n,_ in files];counts=pd.Series(names).value_counts().to_dict()
                seen={r['image_hash'] for r in rows};pre=[];hashlabels={};matched=set()
                for n,data in files:
                    k=filekey(n)
                    if k not in labs:errors.append(f'{n}: etiket bulunamadı');continue
                    matched.add(k)
                    if counts[k]>1:errors.append(f'{n}: tekrarlanan dosya adı');continue
                    try:
                        if data is None:raise ValueError('15 MB sınırını aşıyor')
                        h=read_image(data);truth,w,s,confirm=labs[k]
                        hashlabels.setdefault(h,set()).add((truth,w,s,confirm));pre.append((n,data,h,truth,w,s,confirm))
                    except Exception as e:errors.append(f'{n}: {e}')
                for k in set(labs)-matched:errors.append(f'{k}: fotoğraf yüklenmedi')
                prog=st.progress(0);status=st.empty()
                for i,(n,data,h,truth,w,s,confirm) in enumerate(pre):
                    status.write(f'{i+1}/{len(pre)} — {n}')
                    try:
                        if len(hashlabels[h])>1:raise ValueError('Aynı görüntü için çelişkili etiket/ölçüm.')
                        r=evaluate(data,truth,w,n,seen,s,confirm and checked,run_cracks);rows.append(r);seen.add(h)
                    except Exception as e:errors.append(f'{n}: {e}')
                    prog.progress((i+1)/len(pre))
                status.write('Toplu test tamamlandı.');st.success(f'{len(rows)} geçerli benzersiz görüntü.')
            except Exception as e:st.error(str(e))
    step_label('02','Performans özeti')
    result_table(rows)
    if errors:
        with st.expander(f'Atlanan kayıtlar / hatalar ({len(errors)})'):
            err=pd.DataFrame({'aciklama':errors});st.dataframe(err,hide_index=True);st.download_button('Hata listesini indir',csv_bytes(err),'CE491_Model6_2_test_hatalari.csv','text/csv')
