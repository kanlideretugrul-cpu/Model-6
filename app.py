import io
import pandas as pd
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
from yolo_engine import detect_damage
from auto_rules import assess
from model5_ab import advise, estimate
from yolo_engine import NAMES as DAMAGE
from pathlib import Path
from building_ui import show_building
import site_view
import review_ui
import project_storage as storage
from dashboard_ui import apply_theme, result_card, step_label

st.set_page_config(page_title="CE491 · Bina hasar incelemesi",page_icon="🏗️",layout="wide")
apply_theme()
MAX_BYTES=15*1024*1024
@st.cache_resource(show_spinner='Eğitilmiş model ve CNN ağırlıkları yükleniyor…')
def get_engine():
    from engine import Engine
    return Engine()
@st.cache_resource(show_spinner='SDNET ve DeepCrack ağırlıkları yükleniyor…')
def get_cracks():
    from crack_engine import CrackEngine
    return CrackEngine()

def parse_optional_width(value):
    from engine import parse_optional_width as parse
    return parse(value)

def percent(x): return '—' if x is None else f'%{100*x:.2f}'
def csv_bytes(d): return d.to_csv(index=False).encode('utf-8-sig')
def width_widget(key):
    return st.text_input('Ölçülmüş deprem kaynaklı beton çatlağı genişliği (mm) — opsiyonel',key=key,placeholder='Örn. 1,2 veya boş bırak',help='En geniş doğrulanmış taşıyıcı beton çatlağı. Sıva, rötre veya nedeni bilinmeyen çatlak için boş bırak.')
def read_image(data):
    if len(data)>MAX_BYTES: raise ValueError('Tek fotoğraf en fazla 15 MB olabilir.')
    from engine import pixel_hash
    return pixel_hash(data)

def analyze(data,width,visuals=True):
    from aruco_scale import analyze_card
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

def batch_panel(photos, sid, bid):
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
    st.markdown("**Toplu analiz sonuçları**")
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
                     "YOLO skoru":f"%{100*r['oncelikli_skor']:.1f}" if r.get("oncelikli_skor") is not None else "—", "Öncelikli bulgu":r.get("oncelikli_bulgu",""), "Karar kaynağı":r.get("kaynak",""), "Çatlak analizi":r.get("catlak_analizi",""),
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
    review_ui.review(photos,results,archive_state,bid)


def photos_panel(bid):
    step_label("03","Eleman fotoğrafları ve hasar analizi")
    if st.button('Yeni analiz / temizle'):
        st.session_state['single_id']=st.session_state.get('single_id',0)+1;st.session_state.pop('single_result',None);st.session_state.pop('multi_result',None);st.session_state.pop('one_archive',None);st.rerun()
    sid=st.session_state.get('single_id',0)
    if DEPOT_READY:
        st.info("Uygulamayı yalnızca erişimi kısıtlı bir ortamda kullanın. Analizi başlattığınızda tüm geçerli fotoğraflar Supabase özel arşivine yüklenir. Yalnız seçip doğruladığınız elemanlar bina hesabına eklenir.")
    else:
        st.caption("Ortak depo kapalı. Fotoğraflar Supabase’e kaydedilmiyor.")

    source=st.radio("Fotoğraf kaynağı",["Dosya seç","Fotoğraf çek"],horizontal=True,key=f"source_{sid}")
    if source=="Dosya seç":
        photos=st.file_uploader("Eleman fotoğrafları",type=["jpg","jpeg","png","webp","bmp","tiff","tif"],accept_multiple_files=True,key=f"photo_{sid}",help="Bir veya birden fazla fotoğraf seçin. Fotoğraf başına en fazla 15 MB.")
    else:
        shot=st.camera_input("Fotoğraf çek",key=f"camera_{sid}")
        photos=[shot] if shot else []
    if len(photos)>1:
        batch_panel(photos,sid,bid)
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
            st.markdown("**Analiz sonucu**")
            show_analysis(img,token,w,h,r)
            review_ui.review([img],[(h,r,None)],archive_state,bid)

site_view.header()
DEPOT_READY=storage.gate()
if DEPOT_READY:
    with st.expander("Supabase bağlantısı"):
        review_ui.diagnostics()
if "new_site" in st.session_state:
    created=st.session_state.pop("new_site")
    st.session_state.site_choice=created
    for key,value in list(st.session_state.items()):
        if key.startswith("draft_") and key!="draft_name" and not key.endswith("_map") or key.endswith("_draft"):
            st.session_state[key.replace("draft",created,1)]=value
bid,name=site_view.choose(DEPOT_READY)
if st.session_state.get("active_site")!=bid:
    st.session_state.active_site=bid
    st.session_state.single_id=st.session_state.get("single_id",0)+1
    for field in ("single_result","multi_result","one_archive"):
        st.session_state.pop(field,None)
try:
    show_building(bid,name,photos_panel)
except (ValueError,RuntimeError) as exc:
    st.error(f"İnceleme tamamlanamadı. {exc}")
