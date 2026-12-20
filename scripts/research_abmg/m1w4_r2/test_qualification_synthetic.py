import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from qualify_official_sample_keys import ROLE_NAMES, RoleEvidence, qualify_rows, legacy_group, _test_projection

def rows_for(key,cameras=(1,2,3,4,5),suffix='normal.png'):
    out=[]
    for camera in cameras:
        path=f'product/{key}_C{camera}_{suffix}'
        out.append({'legacy_group_id':legacy_group(path),'relative_path':path,'camera_id':camera,'normal_status':'NORMAL','identity_fields':{},'known_duplicate':False})
    return out

def clear_roles():
    return {n:RoleEvidence('VERIFIED') for n in ROLE_NAMES[:-1]} | {'additional_protected_roles':RoleEvidence('NOT_APPLICABLE_WITH_EVIDENCE')}

class OfficialSampleQualificationTests(unittest.TestCase):
    def test_valid_five_view_sample_passes(self):
        r=qualify_rows(rows_for('obj_0001_CAP'),clear_roles())
        self.assertEqual(r['final_eligible_normal_sample_count'],1)
        self.assertEqual(r['groups_local_only'][0]['dataset_sample_identity_status'],'DATASET_SAMPLE_IDENTITY_VERIFIED')
    def test_missing_view_rejected(self):
        r=qualify_rows(rows_for('obj_0001_CAP',(1,2,3,4)),clear_roles())
        self.assertEqual(r['final_eligible_normal_sample_count'],0)
    def test_repeated_camera_rejected(self):
        r=qualify_rows(rows_for('obj_0001_CAP',(1,2,3,5,5)),clear_roles())
        self.assertEqual(r['final_eligible_normal_sample_count'],0)
    def test_mixed_sample_keys_rejected(self):
        rows=rows_for('obj_0001_CAP',(1,2,3,4))+rows_for('obj_0002_CAP',(5,))
        rows[-1]['legacy_group_id']=rows[0]['legacy_group_id']
        self.assertEqual(qualify_rows(rows,clear_roles())['final_eligible_normal_sample_count'],0)
    def test_support_c64_and_test_overlaps_rejected(self):
        for role in ('support','c64','r2_test_stream'):
            roles=clear_roles(); roles[role]=RoleEvidence('VERIFIED',frozenset({'obj_0001_CAP'}))
            self.assertEqual(qualify_rows(rows_for('obj_0001_CAP'),roles)['final_eligible_normal_sample_count'],0)
    def test_known_content_duplicate_rejected(self):
        rows=rows_for('obj_0001_CAP'); rows[0]['known_duplicate']=True
        self.assertEqual(qualify_rows(rows,clear_roles())['final_eligible_normal_sample_count'],0)
    def test_alias_conflict_rejected(self):
        rows=rows_for('obj_0001_CAP')
        rows[2]['legacy_group_id']='conflicting-legacy-group'
        self.assertEqual(qualify_rows(rows,clear_roles())['final_eligible_normal_sample_count'],0)
    def test_unknown_required_role_rejected(self):
        roles=clear_roles(); roles['additional_protected_roles']=RoleEvidence('UNKNOWN_REQUIRED_PROJECTION_MISSING')
        self.assertEqual(qualify_rows(rows_for('obj_0001_CAP'),roles)['final_eligible_normal_sample_count'],0)
    def test_r2_test_groups_match_both_official_and_r1_membership(self):
        views=[]
        for camera in (1,2,3,4,5):
            path=f"product/obj_0001_CAP_C{camera}_normal.png"
            views.append({"relative_path":path,"camera_id":camera})
        keys, paths, bad, mapping_ok = _test_projection([{"group_id":"frozen-group","views":views}])
        self.assertEqual(keys,{"obj_0001_CAP"})
        self.assertEqual(len(paths),5)
        self.assertEqual(bad,0)
        self.assertTrue(mapping_ok)
        views[4]["relative_path"]="product/obj_0001_CAP_C5_normal_alt.png"
        _, _, bad, mapping_ok = _test_projection([{"group_id":"frozen-group","views":views}])
        self.assertGreater(bad,0)
        self.assertFalse(mapping_ok)

    def test_nine_sample_gate_tracks_input(self):
        nine=sum((rows_for(f'obj_{i:04d}_CAP') for i in range(1,10)),[])
        eight=sum((rows_for(f'obj_{i:04d}_CAP') for i in range(1,9)),[])
        self.assertTrue(qualify_rows(nine,clear_roles())['minimum_n9_support_met'])
        self.assertFalse(qualify_rows(eight,clear_roles())['minimum_n9_support_met'])

if __name__=='__main__': unittest.main(verbosity=2)