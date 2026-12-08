noStroke(); fill(INK); rect(0,0,600,600);
for(let i=0;i<90;i++){ fill(i%4 ? PAPER : LIGHT); const x=random(25,575),y=random(25,575); circle(x,y,i%7===0 ? 3.5 : 1.3); }
push(); translate(300,280); rotate(-0.36);
noFill(); stroke(LEAF); strokeWeight(1);
for(let i=0;i<COUNT;i++) ellipse(0,0,235+i*81,76+i*37);
noStroke(); fill(PIGMENT); circle(0,0,136);
fill(LIGHT); arc(0,0,136,136,HALF_PI,3*HALF_PI,CHORD);
for(let k=0;k<COUNT;k++) {
    const a=0.6+k*2.2, x=(235+k*81)*cos(a)/2, y=(76+k*37)*sin(a)/2;
    fill(k%2 ? PAPER : LIGHT); circle(x,y,15+5*k);
}
pop();
brush.set("cpencil", LEAF, 0.8);
for(let i=0;i<3;i++) brush.line(82,501+i*5,518,501+i*5);
