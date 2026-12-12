"""Independent mathematical checks; no GPU performance claims."""
import json, unittest
from pathlib import Path
import torch
import torch.nn.functional as F


def load(name):
    scope={'torch':torch}
    notebook=json.loads((Path('lab1')/name).read_text())
    for cell in notebook['cells']:
        source=''.join(cell['source'])
        if cell['cell_type']=='code' and any(('def '+n+'(') in source for n in ['gemm','gemm_mac','gemm_io','scaled_dot_product_attention','calc_attn_io','calc_attn_module_mac','calc_attn_module_io','gelu_tanh_python']):
            exec(compile(source,name,'exec'),scope)
    return scope


class Check(unittest.TestCase):
    def test_notebook_variants(self):
        a,b=load('lab1.ipynb'),load('lab1(colab).ipynb')
        for fn in ['gemm','gemm_mac','gemm_io','scaled_dot_product_attention','calc_attn_mac','calc_attn_io','calc_attn_module_mac','calc_attn_module_io','gelu_tanh_python']:
            self.assertEqual(a[fn].__code__.co_code,b[fn].__code__.co_code)

    def test_naive_rectangular_and_empty(self):
        fn=load('lab1.ipynb')['gemm']
        for n,k,m in [(2,3,4),(1,7,1),(3,0,2),(0,3,2)]:
            a=torch.randn(n,k,dtype=torch.float64);b=torch.randn(k,m,dtype=torch.float64)
            torch.testing.assert_close(fn(a,b),a@b)
        with self.assertRaises(ValueError):fn(torch.ones(2,3),torch.ones(4,2))

    def test_counts(self):
        f=load('lab1.ipynb');a=torch.empty(2,3);b=torch.empty(3,5)
        self.assertEqual(f['gemm_mac'](a,b),30)
        self.assertEqual(f['gemm_io'](a,b),124)
        self.assertEqual(f['calc_attn_mac'](2,3,4,5,7),1680)
        # Q,K,V,O compulsory traffic plus seven score-matrix passes.
        self.assertEqual(f['calc_attn_io'](2,3,4,5,7),6384)

    def test_grouped_query_module_macs(self):
        from types import SimpleNamespace
        cfg=SimpleNamespace(hidden_size=8,num_attention_heads=4,num_key_value_heads=2,head_dim=3)
        fn=load('lab1.ipynb')['calc_attn_module_mac']
        self.assertEqual(fn(2,5,7,cfg),4560)
        # Longer cached history changes attention work, not projection work.
        self.assertEqual(fn(2,5,8,cfg)-fn(2,5,7,cfg),240)
        self.assertEqual(fn(1,1,1,cfg),312)

    def test_prefill_module_traffic_model(self):
        from types import SimpleNamespace
        cfg=SimpleNamespace(hidden_size=8,num_attention_heads=4,num_key_value_heads=2,head_dim=3)
        fn=load('lab1.ipynb')['calc_attn_module_io']
        # B=1,L=1: X8,Q12,KV6,expandedKV12,score4,position3.
        self.assertEqual(fn(1,1,1,cfg),692)
        self.assertEqual(fn(2,1,1,cfg),1384)
        with self.assertRaises(ValueError):fn(1,1,7,cfg)

    def test_attention_and_gradients(self):
        fn=load('lab1.ipynb')['scaled_dot_product_attention'];torch.manual_seed(7)
        for mask in [None,torch.tensor([[True,False,False],[True,True,False]]),torch.tensor([[0.,-float('inf'),0.],[0.,0.,-float('inf')]]),torch.zeros(2,3,dtype=torch.bool)]:
            q=torch.randn(1,2,2,4,dtype=torch.float64,requires_grad=True);k=torch.randn(1,2,3,4,dtype=torch.float64,requires_grad=True);v=torch.randn_like(k,requires_grad=True)
            got=fn(q,k,v,mask);want=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
            torch.testing.assert_close(got,want)
            if mask is None:
                ga=torch.autograd.grad(got.sum(),(q,k,v),retain_graph=True);gb=torch.autograd.grad(want.sum(),(q,k,v))
                for x,y in zip(ga,gb):torch.testing.assert_close(x,y)

    def test_gelu_values_and_gradients(self):
        fn=load('lab1.ipynb')['gelu_tanh_python'];x=torch.linspace(-8,8,81,dtype=torch.float64,requires_grad=True)
        y=fn(x);ref=F.gelu(x,approximate='tanh');torch.testing.assert_close(y,ref)
        torch.testing.assert_close(torch.autograd.grad(y.sum(),x)[0],torch.autograd.grad(ref.sum(),x)[0])

if __name__=='__main__':unittest.main()
