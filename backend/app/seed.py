"""SAMPLE educational summaries, paraphrased from memory of WHO fact-sheet topics. Verify against the linked source."""
from .db import Session, Document, Chunk
from . import rag
W = "https://www.who.int/news-room/fact-sheets/detail/"
# title, url slug, text, [(subject, type, relation, object, type)]
DATA = [
("Diabetes", "diabetes", "Diabetes is a chronic disease affecting blood glucose. Symptoms can include thirst, frequent urination, blurred vision and tiredness. It raises the risk of cardiovascular disease, including heart attack and stroke. Obesity is a risk factor for type 2 diabetes. Treatments include insulin and metformin.",
 [("Diabetes","Disease","increases risk of","Cardiovascular disease","Disease"),("Obesity","RiskFactor","risk factor for","Diabetes","Disease"),("Metformin","Medication","used to treat","Diabetes","Disease"),("Thirst","Symptom","symptom of","Diabetes","Disease")]),
("Hypertension", "hypertension", "Hypertension is high blood pressure and often has no symptoms. It is a major risk factor for cardiovascular disease. Obesity, high salt intake and physical inactivity raise risk. Medicines include ACE inhibitors.",
 [("Hypertension","Condition","risk factor for","Cardiovascular disease","Disease"),("Obesity","RiskFactor","risk factor for","Hypertension","Condition"),("ACE inhibitors","Medication","used to treat","Hypertension","Condition")]),
("Cardiovascular disease", "cardiovascular-diseases-(cvds)", "Cardiovascular diseases are disorders of the heart and blood vessels. Risk factors include high blood pressure, raised blood glucose, obesity and tobacco use. Heart attack may cause chest pain and shortness of breath.",
 [("Tobacco use","RiskFactor","risk factor for","Cardiovascular disease","Disease"),("Chest pain","Symptom","symptom of","Cardiovascular disease","Disease")]),
("Obesity", "obesity-and-overweight", "Obesity is excess fat that can impair health. It raises the risk of type 2 diabetes, heart disease and some cancers.",
 [("Obesity","RiskFactor","risk factor for","Cardiovascular disease","Disease")]),
("Asthma", "asthma", "Asthma is a chronic lung disease. Symptoms include cough, wheeze, shortness of breath and chest tightness. Inhaled corticosteroids and bronchodilators are used for treatment.",
 [("Wheeze","Symptom","symptom of","Asthma","Disease"),("Inhaled corticosteroids","Medication","used to treat","Asthma","Disease")]),
("Anaemia", "anaemia", "Anaemia means low red blood cells or haemoglobin. It can cause tiredness, weakness, dizziness and shortness of breath. Iron deficiency is a common cause.",
 [("Iron deficiency","Condition","common cause of","Anaemia","Condition"),("Tiredness","Symptom","symptom of","Anaemia","Condition")]),
]

def seed():
    for title, slug, text, rels in DATA:
        name = f"SAMPLE - {title}"
        with Session() as s:
            d = s.query(Document).filter_by(filename=name, uploaded_by=None).first()
            if not d:
                d = Document(filename=name, file_type="txt", processing_status="processing", text=text,
                             source_url=W + slug, entities=sorted({x for r in rels for x in (r[0], r[3])}))
                s.add(d); s.commit()
            done = s.query(Chunk).filter_by(document_id=d.id).count()
        if not done:
            rag.ingest(d.id, extract=False)
        try:
            rag.add_triples(d.id, [dict(subject=a, subject_type=b, relation=c, object=e, object_type=f,
                                        description="Sample relationship; verify with source.") for a,b,c,e,f in rels])
        except Exception as ex:
            rag.log.warning("graph seed skipped: %s", ex)
