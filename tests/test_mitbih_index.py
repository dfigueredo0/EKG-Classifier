from ekgclf.data.mitbih import _load_index_from_csv


def test_blank_patient_id_is_minus_one(tmp_path):
    p = tmp_path / "idx.csv"
    p.write_text("record,start_s,end_s,label,patient_id\n100,0,10,N,\n101,0,10,N,7\n")
    w = _load_index_from_csv(p)
    assert [x.patient_id for x in w] == [-1, 7]
