"""Single inspection workspace. Illustrative massing, no structural calculations."""
from datetime import date
from math import sqrt
import streamlit as st
import folium
from streamlit_folium import st_folium
import project_storage as db
from dashboard_ui import step_label


def header():
    st.html("""<style>
    .block-container{padding-top:4.5rem;max-width:1240px}
    .ce-hero{background:linear-gradient(115deg,#102940,#174967 78%,#126766);margin-bottom:0}
    .ce-step span{background:#d5efed;color:#086661}
    .ce-step{font-size:1.16rem}
    [data-testid=stVerticalBlockBorderWrapper]{background:#fff}
    </style>
    <div class="ce-hero"><div class="ce-kicker">GTÜ &nbsp; / &nbsp; CE491 &nbsp; • &nbsp; MODEL 6.2</div>
    <h1>Bina hasar incelemesi</h1><p>Deprem sonrası görsel ön değerlendirme · Araştırma prototipi</p></div>""")
    step_label("01","Bina bilgileri")


def choose(online):
    names={}
    if online:
        try:
            names={r['id']:r['name'] for r in db.get_rows('ce491_buildings_v4')}
        except Exception as exc:
            st.warning(f"Bina listesi alınamadı. {exc}")
            online=False
    left,right=st.columns([3,2])
    with left:
        bid=st.selectbox("Bina kaydı", [None,*names],format_func=lambda k:names.get(k,"Yeni bina / taslak"),
                         key="site_choice")
    with right:
        if bid:
            st.caption("Seçilen bina")
            st.text(names[bid])
        else:
            name=st.text_input("Bina adı",max_chars=200,key="draft_name",placeholder="Örn. Çınar Apartmanı").strip()
    if not bid and online and st.button("Binayı oluştur ve seç",disabled=not name):
        try:
            row=db.insert("ce491_buildings_v4",{"name":name})
            st.session_state.new_site=row['id']
            st.rerun()
        except Exception as exc:
            st.error(f"Bina oluşturulamadı. {exc}")
    if not bid:
        st.caption("Taslakta fotoğraf analizi ve PDF kullanılabilir. Eleman kaydı için önce binayı oluşturun veya seçin." if online else
                   "Çevrimdışı taslak · Ortak kayıtlar kullanılamıyor.")
    st.caption("Bina değiştirildiğinde açık fotoğraf listesi temizlenir. Önce kayıt işlemini tamamlayın.")
    return bid,names[bid] if bid else name


def massing(area,floors):
    demo=not area or not floors
    if floors and floors>100:
        st.caption("Şematik görünüm en fazla 100 kat için kullanılabilir.")
        return
    n=int(floors or 5)
    side=sqrt(area or 225)
    scale=min(150/side,194/(3*n))
    w,h=side*scale,3*n*scale
    bays=max(2,min(14,round(side/3.6)))
    walls=''.join(f'<div class="facade" style="transform:rotateY({i*90}deg) translateZ({w/2}px)"></div>' for i in range(4))
    st.html(f"""<style>
    .scene6{{height:296px;overflow:hidden;position:relative;border-radius:14px;background:
    radial-gradient(#c6d9e4 0.8px,transparent 1px) 0 0/16px 16px,linear-gradient(#eef6fa,#e1ecf4)}}
    .scene6 .mass{{position:absolute;top:50%;left:50%;width:{w}px;height:{n*h}px;
    transform-style:preserve-3d;animation:orbit6 28s linear infinite}}
    .scene6:hover .mass{{animation-play-state:paused}}
    @keyframes orbit6{{from{{transform:translate(-50%,-50%) rotateX(-22deg) rotateY(-32deg)}}
    to{{transform:translate(-50%,-50%) rotateX(-22deg) rotateY(328deg)}}}}
    @media(prefers-reduced-motion:reduce){{.scene6 .mass{{animation-play-state:paused}}}}
    .scene6 .facade{{position:absolute;inset:0;backface-visibility:hidden;background:
    linear-gradient(to bottom,#b6c9d6 6%,#eff6fa 6% 18%,transparent 18% 78%,#dae6eb 78% 94%,#7493a8 94%) 0 0/100% {h}px,
    linear-gradient(to right,#f2f7fa 12%,#234961 12% 20%,#467890 20% 49%,#bdd4dc 49% 53%,#34647b 53% 87%,#f2f7fa 87%) 0 0/{w/bays}px 100%}}
    .scene6 .facade:nth-child(even){{filter:brightness(.8)}}
    .scene6 .roof{{position:absolute;inset:0;height:{w}px;transform-origin:top;transform:translateZ({w/2}px) rotateX(90deg);
    background:#9cb7c6;box-shadow:inset 0 0 0 4px #f9ffff,inset 0 0 0 6px #66869a}}
    .scene6 .roof:after{{content:"";display:block;margin:18%;width:28%;height:22%;background:#edf4f7;box-shadow:3px 4px #54748c}}
    .scene6 small{{position:absolute;top:14px;left:16px;color:#235370;font:bold 11px sans-serif;letter-spacing:2px}}
    </style><div class="scene6" role="img" aria-label="Şematik bina görünümü"><small>3B &nbsp; / &nbsp; {'ÖRNEK' if demo else 'KÜTLE'}</small>
    <div class="mass">{walls}<div class="roof"></div></div>""")
    st.caption(f"{n} kat · {side:.1f} × {side:.1f} m · Kare plan ve 3 m kat yüksekliği varsayımı. Şematiktir.")


def location(k):
    manual=st.toggle("Koordinatları elle gir",key=k+"_manual")
    point=None
    if manual:
        a,b=st.columns(2)
        lat=a.number_input("Enlem",-90.,90.,value=None,format="%.6f",key=k+"_lat")
        lon=b.number_input("Boylam",-180.,180.,value=None,format="%.6f",key=k+"_lon")
        if lat is not None and lon is not None:
            point=(lat,lon)
    else:
        st.caption("Haritada yakınlaştırıp binaya tıklayın. Harita katmanı OpenStreetMap üzerinden yüklenir.")
        rev=st.session_state.get(k+"_rev",0)
        token=f"{k}_location_{rev}"
        old=st.session_state.get(token)
        m=folium.Map(location=old or [40.81,29.4],zoom_start=17 if old else 10,control_scale=True)
        if old:
            folium.Marker(old,tooltip="İnceleme konumu").add_to(m)
        response=st_folium(m,height=280,use_container_width=True,key=token+"_map",
                            returned_objects=["last_clicked"],wrap_longitude=True)
        click=(response or {}).get("last_clicked")
        point=old
        if click:
            point=(round(click["lat"],6),round(click["lng"],6))
            if point!=old:
                st.session_state[token]=point
                st.rerun()
        if old and st.button("Konumu temizle",key=k+"_clear"):
            st.session_state[k+"_rev"]=rev+1
            st.rerun()
    if point:
        st.success(f"Enlem {point[0]:.6f}  ·  Boylam {point[1]:.6f}")
    else:
        st.caption("Konum seçilmedi.")
    return point


def identity(k,name):
    model,details,geo=st.columns([.9,1.04,1.24],gap="medium")
    with details:
        number=st.text_input("Bina no / saha kodu",key=k+"_no",max_chars=60)
        a,b=st.columns(2)
        floors=a.number_input("Kat sayısı",min_value=1,value=None,step=1,key="floors_"+k)
        area=b.number_input("Taban alanı (m²)",min_value=0.01,value=None,key="area_"+k)
        st.caption("Serbest kat sayısını girin.")
        year=st.number_input("Yapım yılı",min_value=1,max_value=date.today().year,value=None,key=k+"_year")
        usage=st.text_input("Kullanım amacı",key=k+"_usage",placeholder="Konut, okul, iş yeri…",max_chars=100)
        system=st.selectbox("Taşıyıcı sistem",["Betonarme","Diğer"],key=k+"_system")
    with model:
        st.markdown("**Bina görünümü**")
        massing(area,floors)
    with geo:
        st.markdown("**Konum**")
        coords=location(k)
    return dict(name=name,number=number,year=year,usage=usage,coords=coords),area,floors,system
