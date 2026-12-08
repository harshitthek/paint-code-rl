noStroke(); fill(LIGHT); circle(412,148,113);
for(let layer=0;layer<3;layer++) {
    fill([LEAF, PIGMENT, INK][layer]);
    beginShape(); vertex(0,600);
    for(let x=-8;x<=608;x+=8) {
        const peak = 1-abs(((x+90*layer)%265)/132.5-1);
        const y=310+layer*76-peak*(121-layer*19)+14*noise(x/76,layer);
        vertex(x,y);
    }
    vertex(608,600); endShape(CLOSE);
}
for(let t=0;t<COUNT;t++) {
    const x=65+t*455/(COUNT-1), y=452-24*sin(t*1.9);
    brush.set("charcoal", INK, 1.6);
    brush.line(x,y-81,x,y+40);
    for(let b=0;b<10;b++) {
        const w=4+2.4*b, top=y-77+8*b;
        brush.line(x,top,x-w,top+19); brush.line(x,top+2,x+w,top+20);
    }
}
stroke(LIGHT); strokeWeight(1); noFill();
for(let j=0;j<5;j++) {
    beginShape(); for(let x=0;x<=600;x+=12) vertex(x,505+j*12+11*sin(x/95+j/3)); endShape();
}
