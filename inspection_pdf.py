"""Create a Turkish A4 inspection report entirely in memory."""
from datetime import datetime
from io import BytesIO
from xml.sax.saxutils import escape
from zoneinfo import ZoneInfo
from pathlib import Path
from functools import lru_cache

from matplotlib import get_data_path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer
from building_rules import aggregate


@lru_cache(maxsize=1)
def fonts():
    folder=Path(get_data_path())/'fonts'/'ttf'
    for key,file in [('CE','DejaVuSans.ttf'),('CEBold','DejaVuSans-Bold.ttf')]:
        pdfmetrics.registerFont(TTFont(key,str(folder/file)))


def fmt(x):
    if x is None or x=="":return "—"
    if isinstance(x,bool):return "Evet" if x else "Hayır"
    if isinstance(x,float):return f"{x:.8g}".replace(".",",")
    return str(x)


def report(p):
    fonts()
    buf=BytesIO()
    doc=SimpleDocTemplate(buf,pagesize=A4,leftMargin=40,rightMargin=40,topMargin=68,bottomMargin=64,
                          title="CE491 | Bina hasar incelemesi")
    now=datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%d.%m.%Y  %H.%M")
    navy="#17344C"
    teal="#086E71"
    def chrome(canvas,doc):
        canvas.saveState()
        canvas.setFillColor(colors.HexColor(navy))
        canvas.rect(0,795,A4[0],47,fill=1,stroke=0)
        canvas.setFillColor(colors.white)
        canvas.setFont("CEBold",10)
        canvas.drawString(46,813,"CE491   /   BİNA HASAR İNCELEMESİ")
        canvas.setFont("CE",9)
        canvas.drawRightString(549,813,now+"   ·   TSİ")
        canvas.setStrokeColor(colors.HexColor("#BACEDA"))
        canvas.line(46,50,549,50)
        canvas.setFillColor(colors.HexColor(navy))
        canvas.setFont("CE",8)
        canvas.drawString(46,34,"GTÜ  /  İnşaat Mühendisliği     •     Araştırma prototipi     •     Model 6.2")
        canvas.drawRightString(549,34,f"Sayfa {doc.page}")
        canvas.restoreState()
    def para(v,size=9,bold=False,color=navy,keep=False):
        s=ParagraphStyle("text",fontName="CEBold" if bold else "CE",fontSize=size,
                         leading=size*1.38,textColor=colors.HexColor(color),keepWithNext=keep)
        return Paragraph(escape(" ".join(fmt(v).split())),s)
    flow=[]
    def heading(text):
        flow.extend([Spacer(1,12),para(text,12,True,teal,True),Spacer(1,5)])
    def grid(rows,widths,head=False):
        items=[[para(cell,8.5,(not i and head) or (not head and j%2==0),
                     "#FFFFFF" if head and not i else navy) for j,cell in enumerate(row)] for i,row in enumerate(rows)]
        styles=[("VALIGN",(0,0),(-1,-1),"TOP"),("TOPPADDING",(0,0),(-1,-1),5),
                ("BOTTOMPADDING",(0,0),(-1,-1),5),
                ("ROWBACKGROUNDS",(0,0),(-1,-1),[colors.HexColor("#EDF4F7"),colors.HexColor("#F8FAFC")])]
        if head:styles.append(("BACKGROUND",(0,0),(-1,0),colors.HexColor(navy)))
        flow.append(Table(items,colWidths=widths,repeatRows=int(head),style=TableStyle(styles)))
    site=p["site"]
    r=p["result"]
    ext=p["exterior"]
    inside=p["interior"]
    coords=site["coords"]
    rows=p["element_snapshot"]
    unique=aggregate(rows)
    flow.extend([para(site["name"] or "İsimsiz bina",19,True),Spacer(1,6),
                 para("Bina ön tahmini  /  "+(r.get("grade") or "Taslak · Değerlendirme tamamlanmadı"),13,True,teal),
                 para(r["reason"]),Spacer(1,6),
                 para("Araştırma amaçlıdır. Resmî hasar tespiti, yapıya giriş veya kullanım izni yerine geçmez.",9,True,"#923F2B")])
    heading("01    Bina bilgileri")
    grid([["Bina no",site["number"],"Kullanım",site["usage"]],
          ["Serbest kat",p["free_floors"],"Taban alanı (m²)",p["area"]],
          ["Yapım yılı",site["year"],"Taşıyıcı sistem",p["system"]],
          ["Özel sistem / yapı",p["special"],"Kapsam",p["category_label"]],
          ["Enlem",f"{coords[0]:.6f}" if coords else None,"Boylam",f"{coords[1]:.6f}" if coords else None]],
          [118,130,116,138])
    heading("02    Dışarıdan inceleme")
    grid([["Tam göçme",ext["full"],"Kat göçmesi",ext["partial"]],
          ["Öteleme (d/h)",ext["drift"],"Dönme (°)",ext["rotation"]],
          ["Oturma (hu/h)",ext["settlement"],"Kullanım engeli",ext["blocked"]],
          ["İç inceleme tehlikeli",ext["unsafe"],"Dış inceleme",p["exterior_reason"]]], [118,90,100,194])
    heading("03    İç inceleme ve kayıt özeti")
    grid([["Kritik kat",inside.get("critical_floor"),"İnceleme tam",inside.get("complete")],
          ["Ruhsat tarihi",inside.get("permit_date"),"4708 kapsamında",inside.get("law4708")],
          ["Taşıyıcı dışı hasar",inside.get("nonstructural"),"Kritik kat düşey C / D",f"{r['vertical_C']} / {r['vertical_D']}" if "vertical_C" in r else None],
          ["Benzersiz eleman",len(unique),"Kayıtlı fotoğraf",len(rows)]],[118,110,137,137])
    flow.extend([Spacer(1,7),para("Çizgi, girilmeyen veya uygulanmayan bilgiyi gösterir. Yalnızca binaya kaydedilmiş doğrulanmış elemanlar listelenir. Aynı kat ve koddaki fotoğraflar için en ağır doğrulanmış sınıf esas alınır.",8.5),
                 para("Yöntem   EK-1, §2.2.1–2.2.2.1, Şekil 2.8   /   CE491 araştırma uygulaması",8.5)])
    if rows:
        heading("04    Fotoğraflara göre doğrulanmış elemanlar")
        table=[["Kat","Kod","Tür","Fotoğraf","Model","Onay","mm"]]
        for row in rows:
            d=row.get("payload") or {}
            table.append([row["floor"],row["element_code"],row["element_type"],d.get("filename"),
                          d.get("nihai_sinif"),row["confirmed_grade"],d.get("kullanilan_mm")])
        grid(table,[45,68,67,164,52,49,57],True)
    doc.build(flow,onFirstPage=chrome,onLaterPages=chrome)
    return buf.getvalue()
