noStroke(); fill(LEAF); rect(78,83,444,435);
fill(PAPER); rect(98,101,404,398);
fill(LIGHT); circle(409,182,105);
const x=244, base=458, top=315;
for(let i=0;i<COUNT*2;i++) {
    const w=265-i*29;
    fill([PIGMENT, PAPER, INK, LIGHT][i%4]);
    arc(x,top,w,w,PI,TWO_PI,CHORD); rect(x-w/2,top-1,w,base-top);
}
fill(PAPER); rect(378,259,93,199);
brush.set("HB", INK, 0.7);
for(let j=0;j<9;j++) brush.line(381,270+j*19,465,270+j*19);
noStroke(); fill(INK); rect(82,499,438,12);
