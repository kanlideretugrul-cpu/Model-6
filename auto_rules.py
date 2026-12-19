"""One shared decision path for the interactive page and accuracy tests."""
from decision_r2 import band,card_check

DAMAGE_D={'core_crushing','rebar_fracture','permanent_axial_shortening','permanent_shear_deformation'}
DAMAGE_B={'exposed_rebar','cover_crushing','cover_spalling'}

def assess(raw,rows,width,card,pixel,*,votes=()):
    def pick(allowed,default):
        # Same validation order as majority() for tied votes.
        valid=[v for v in votes if v in allowed]
        return max(valid,key=valid.count) if valid else default
    original=raw
    labels={d['class'] for d in rows}
    out=dict(ham_tahmin=raw,girilen_mm=width,catlak_analizi='Atlandı',kullanilan_mm=None)
    def done(g,reason,source,review=False):
        out.update(nihai_sinif=g,gerekce=reason,kaynak=source,kontrol=review or g is None or original!=raw)
        return out
    severe=DAMAGE_D|{'rebar_buckling_severe'}
    strong={d['class'] for d in rows if d['confidence']>=.50}
    if labels & severe:
        weak=not bool(strong & severe)
        reason=('Düşük skorlu ağır hasar adayı. ' if weak else 'Ağır hasar adayı. ')
        return done('D',reason+'Çatlak analizi atlandı. Sahada doğrulayın.','YOLO',True)
    if raw=='D':
        return done('D','Görsel model ağır hasar öngörüyor. Çatlak analizi atlandı.','MRDenseNet',True)
    if labels & {'rebar_buckling','rebar_buckling_mild'}:
        grade='C' if 'rebar_buckling_mild' in labels or raw=='C' else pick('CD','C')
        return done(grade,'Donatı burkulması adayı. Çatlak analizi atlandı. Burkulma şiddetini sahada doğrulayın.','YOLO ve görsel oylar',True)
    if raw not in ('O','A','B','C','D'):
        if width is None and not (strong & DAMAGE_B):
            return done(None,'Görsel çoğunluk yapısal sınıf önermedi. Sıva olasılığını ve varsa YOLO bulgularını sahada doğrulayın.','MRDenseNet')
        raw=pick('ABCD' if labels else 'OABCD','A')
    # A weak cover-only finding must not independently lift a lower grade.
    # Exposed steel remains a structural candidate even at a low score.
    steel='exposed_rebar' in labels
    floor_b=steel or bool(strong & DAMAGE_B)
    if width is not None:
        g=band(width)
        if not g:raise ValueError('Genişliği pozitif girin veya boş bırakın.')
        out['kullanilan_mm']=width
        if g=='A' and floor_b:
            return done('B','Beton veya donatı hasarı adayı ölçümün üzerinde. Bulguyu doğrulayın.','YOLO ve manuel ölçüm',True)
        return done(g,'Girilen çatlak genişliği esas alındı.'+(' Görsel tahmin daha ağır. Ek hasarı kontrol edin.' if 'OABCD'.index(raw)>'OABCD'.index(g) else ''),'Manuel ölçüm', 'OABCD'.index(raw)>'OABCD'.index(g) or bool(labels & DAMAGE_B))
    if labels & DAMAGE_B:
        if not floor_b:
            return done(raw,'Düşük skorlu kabuk hasarı adayı var. Görsel tahmin korundu. Adayı yerinde kontrol edin.','MRDenseNet ve YOLO',True)
        return done('C' if raw=='C' else 'B','Kabuk betonu veya donatı hasarı adayı var. Otomatik çatlak ölçümü atlandı.','YOLO ve MRDenseNet',True)
    def check_o(detail,reason):
        # A pixel, patch or weak box alone is not sufficient evidence.
        sd=bool(detail.get('sdnet_catlak_adayi'))
        seg=bool(detail.get('segment_catlak_adayi'))
        grade=pick('AB',None)
        corroborated=sd and seg and (grade is not None or 'concrete_crack' in strong)
        if corroborated:
            return done(grade or 'A', reason+' İki çatlak modülü ve ek görsel bulgu çatlak yönünde. Genişliği yerinde ölçün.',
                        'SDNET, DeepCrack ve görsel destek',True)
        return done('O',reason+' Çatlak adayı görsel O tahminiyle çelişiyor. O tahmini hasarsızlığı kanıtlamaz. Yerinde kontrol edin.',
                    'MRDenseNet ve çatlak kontrolü',True)
    def fallback(reason):
        signal=bool('concrete_crack' in labels or c.get('segment_catlak_adayi') or c.get('sdnet_catlak_adayi') or band(c.get('kart_tahmin_mm')))
        if raw=='O' and signal:
            return check_o(c,reason)
        return done(raw,reason+' Görsel tahmin korundu.','MRDenseNet',True)
    try:
        c=card()
    except ValueError as exc:
        out['kart_uyari']=str(exc)
        c=None
    if c is not None:
        out.update(_detail=c,catlak_analizi='ArUco',kenar_mm=c.get('kart_tahmin_mm'),maske_mm=c.get('maske_kesit_mm'))
        if c.get("yontem")=="subpixel":
            out.update(profil_medyan_mm=c.get("profil_medyan_mm"),kesit_sayisi=c.get("kesit_sayisi"),
                       tarama_payi_mm=c.get("tarama_payi_mm"),sinir_yakin=c.get("sinir_yakin"))
            w=c.get("kart_tahmin_mm")
            if not c.get("olcum_adayi_uygun") or not band(w):
                return fallback("Ölçüm için yeterli kesit yok. Daha yakın çekin veya ölçüm girin.")
            if c.get("sinir_yakin",True):
                return fallback("Ölçüm sınıf sınırına yakın. Genişliği doğrulayın.")
        else:
            w=card_check(c)
        if w:
            out['kullanilan_mm']=w
            if raw==band(w):
                return done(raw,'Ölçüm kalite kontrolünü geçti. MRDenseNet aynı sınıfı önerdi.','ArUco ve MRDenseNet')
            return done('C' if raw=='C' else band(w),'Kart ölçümü ve görsel tahmin uyuşmuyor. Genişliği sahada doğrulayın.','ArUco ve görsel kontrol',True)
        return fallback('Kart ölçümleri tutarsız. Genişliği doğrulayın.')
    p=pixel()
    out.update(_detail=p,catlak_analizi='Piksel')
    if raw=='O' and (p['segment_catlak_adayi'] or p['sdnet_catlak_adayi'] or 'concrete_crack' in labels):
        return check_o(p,'Ölçek yok.')
    return done(raw,'Kullanılabilir ölçek yok. Yalnız görsel model tahmini.','MRDenseNet',True)
