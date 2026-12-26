from film import *

def ints(f):
    x=np.linspace(0,f.X,40001); H=f.H(x); u=f.q/H
    from scipy.integrate import simpson
    I=lambda y:2*simpson(y,x=x)
    return np.array([I(H-f.a),I(u-f.U),I((H-f.a)*(u-f.U))])
def test(U,beta,name):
    f=Film(U,beta); A=f.al; e=2e-3
    mk=lambda a,u:Film(u,beta,a=a,A=A,X=f.X)
    d4=lambda g:(8*(g(e)-g(-e))-(g(2*e)-g(-2*e)))/(12*e)
    N,J,P=ints(f)
    Pa=d4(lambda h:ints(mk(1+h,U)))[2]; PU=d4(lambda h:ints(mk(1,U+h)))[2]
    c=f.c; xs=np.linspace(-40,40,16001); dx=xs[1]-xs[0]
    Ha=d4(lambda h:mk(1+h,U).H(xs)); HU=d4(lambda h:mk(1,U+h).H(xs)); Hx=(f.H(xs+1e-4)-f.H(xs-1e-4))/2e-4
    sg=np.array([1,-1]); As=(Pa+J+sg*c*(PU+N))/PU; F0=c**3*(U/c+sg)**2/2
    C=np.sum(As**2/F0)/8
    print(f"--- {name}: U={U:.4f} beta={beta} top={f.top:.5f}  P+UN+aJ={P+U*N+J:.1e}  P_U={PU:.6f}>0")
    for lab,W in(("off-centre bump",lambda x:np.exp(-(x-3)**2/8)),("centred",lambda x:np.exp(-x*x/8))):
        w0=W(xs); d=np.sum(w0*Hx)*dx
        lin=sum((np.sum(w0*(Ha+(s*c-a)*HU))*dx)**2/F for s,a,F in zip(sg,As,F0))/8
        for w in(4e-4,2e-4,1e-4):
            L=f.loss(W,w); print(lab,w,'omega*L/(C d^2)=',w*L/(C*d*d) if abs(d)>1e-6 else None,'L/(omega*lin)=',L/w/lin if abs(d)<=1e-6 else None)
    # reflection from Z0: general slopes
    e1=np.array([N,J]); Na,Ja,_=d4(lambda h:ints(mk(1+h,U))); NU,JU,_=d4(lambda h:ints(mk(1,U+h)))
    A_=As[0]; D1=Na+(c-A_)*NU; D2=Ja+(c-A_)*JU
    R1=(D2/c-D1)/(2*(U-c)); T1=(D1+D2/c)/(2*(U+c)); o=f.solve(1e-4)
    print('slopes R',R1,o[0].imag/1e-4,' T',T1,o[1].imag/1e-4,'unitarity',abs(o[4])**2+abs(o[1])**2-1)
    # sum rules, balanced probe : static and M0,M2 for off-centre
    return f
test(np.sqrt(.9),None,'cubic'); test(.85,None,'cubic')
test(np.sqrt(.9),1.,'retarded'); test(-np.sqrt(.8),1.,'retarded'); test(np.sqrt(.7),.1,'retarded')
