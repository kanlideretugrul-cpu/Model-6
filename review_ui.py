"""Keep the private photo archive separate from confirmed building records."""
from uuid import uuid4
import streamlit as st

from building_rules import GRADES,TYPES
from dashboard_ui import step_label
import project_storage as db


def diagnostics():
    if st.button("Supabase bağlantısını kontrol et"):
        try:
            db.check_connection()
        except Exception as exc:
            st.error(f"Bağlantı hatası · {exc}")
        else:
            st.success("Özel depo ve üç tablo okunabiliyor. Yazma işlemleri kayıt sırasında doğrulanır.")


def archive(photos,validate,previous=None):
    state=previous or {"id":uuid4().hex,"saved":{},"errors":{}}
    try:
        db.check_bucket()
    except Exception as exc:
        state["error"]=str(exc)
        return state
    state.pop("error",None)
    for i,photo in enumerate(photos,1):
        if i in state["saved"]:
            continue
        try:
            data=photo.getvalue()
            h=validate(data)
            path=db.archive_photo(data)
            state["saved"][i]=(h,path)
            state["errors"].pop(i,None)
        except Exception as exc:
            state["errors"][i]=str(exc)
    return state


def archive_status(photos,state,validate):
    if not state:
        return
    if state.get("error") or state["errors"]:
        if st.button("Arşivi yeniden dene",key="retry_"+state["id"]):
            archive(photos,validate,state)
    if state.get("error"):
        st.error("Supabase arşivine erişilemedi. "+state["error"])
    for i,msg in state["errors"].items():
        st.error(f"{i} · {photos[i-1].name} arşivlenemedi. {msg}")
    if state["saved"]:
        st.success(f'Özel arşivde {len(state["saved"])} / {len(photos)} fotoğraf var. Bina kaydı için aşağıda doğrulama yapın.')


def review(photos,results,state,bid):
    if not state or state.get("error"):
        return
    eligible=[(i,p,h,r) for i,(p,(h,r,err)) in enumerate(zip(photos,results),1)
              if not err and r and i in state["saved"] and h==state["saved"][i][0]]
    if not eligible:
        return
    st.markdown("**Eleman doğrulama ve kayıt**")
    if not bid:
        st.info("Bina kaydı için sayfanın başında bina seçin. Bina değişince fotoğraf listesi temizlenir.")
        return
    st.caption("Aynı elemanın farklı açıları için aynı kat ve kodu kullanın. Sıva çatlaklarını arşivde bırakın. YOLO skoru tespit skorudur, sınıf doğruluğu göstermez.")
    prefix=state["id"]+"_"+str(bid)
    selected=[]
    history=state.setdefault("history",{}).setdefault(str(bid),{})
    with st.form("review_"+prefix):
        for i,p,h,r in eligible:
            label=r.get("nihai_sinif") or "Sıva olasılığı"
            st.divider()
            image,description=st.columns([1,4])
            from PIL import Image,ImageOps
            import io
            with Image.open(io.BytesIO(p.getvalue())) as original:
                thumb=ImageOps.exif_transpose(original).convert("RGB")
                thumb.thumbnail((200,145))
                image.image(thumb)
            description.text(f"{i} · {p.name}")
            description.markdown(f"**Model tahmini · {label}**")
            score=r.get("oncelikli_skor")
            if score is not None:
                description.caption(f"{r['oncelikli_bulgu']} · YOLO %{100*score:.1f}")
            if history.get(i,(False,))[0]:
                st.success(history[i][1])
                continue
            if r.get("kontrol"):
                st.caption("Saha doğrulaması gerekli. "+r.get("gerekce",""))
            key=prefix+"_"+str(i)
            a,b,c,d=st.columns(4)
            floor=a.text_input("Kat kodu",key=key+"_floor",placeholder="Z")
            code=b.text_input("Eleman kodu",key=key+"_code",placeholder="S01")
            typ=c.selectbox("Eleman tipi",TYPES,index=None,key=key+"_type")
            grade=d.selectbox("Doğrulanan sınıf",GRADES,index=None,key=key+"_grade")
            confirmed=st.checkbox("Elemanı ve sınıfını sahada doğruladım, binaya ekle",key=key+"_ok")
            if confirmed:
                selected.append(dict(number=i,name=p.name,data=p.getvalue(),hash=h,path=state["saved"][i][1],
                                     result=r,confirmed=True,grade=grade,type=typ,code=code,floor=floor))
        submit=st.form_submit_button("Seçilen elemanları binaya kaydet",type="primary")
    if submit:
        if not selected:
            st.warning("En az bir doğrulanmış eleman seçin.")
        else:
            try:
                history.update(db.save_reviewed(bid,selected))
            except Exception as exc:
                st.error(f"Kayıt kontrol edilemedi. {exc}")
            else:
                st.rerun()
    for i,(ok,message) in history.items():
        if not ok:
            st.error(f"{i}. fotoğraf · {message}")
