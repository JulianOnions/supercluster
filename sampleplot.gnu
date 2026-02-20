set macros

set terminal wxt 0 size 1024,768
#f1 = "out/sc1031_members-m200c=1.15e+13.txt"
#f2 = "out/sc1031_members-mvir=1.00e+14.txt"
#f3 = "out/sc1922_members-mvir=2.91e+13.txt"

f1 = "out2/sc1031_members-mvir=1.00e+14.txt"
f2 = "out2/sc1031_members-mvir=1.00e+14.txt"
f3 = "out2/sc1922_members-mvir=2.91e+13.txt"

using = "using 2:3:1 with  labels point pt"
plot f1 @using 7 ps 3      lc "green"  offset char 0,-1 tc "green"  t "13.2 m200c" lc "green", \
     f2 @using 2 ps 4 lw 3 lc "purple" offset char 0,1  tc "purple" t "14.0 mvir"  lc "purple" ,\
     f3 @using 5 ps 2      lc "red"    offset char 0,2  tc "red"    t "13.2 mvir"  lc "red" 
set terminal wxt 1

using = "using 2:3:1 with points pt"

plot f1 @using 7  lc "green"    t "13.2 m200c", \
     f2 @using 2  lc "purple"  t "14.0 mvir" ,\
     f3 @using 5  lc "red"     t "13.2 mvir" 
#set terminal wxt 1
#plot "out/sc1922_members-mvir=2.91e+13.txt" using 2:3:1 t "13.2 mvir" with labels point pt 5 lc "red" offset char 1,2 tc "red" lc "red"

