const assert=require('node:assert/strict');
const fs=require('node:fs'),vm=require('node:vm');
const E=require('./engine.js');
assert(E.GRID.every(row=>row.length===13));
for(let p=0;p<4;p++){
  const s=E.advance(E.initial(),{prediction:p,label:p,confidence:.7},.7);
  assert.equal(s.accepted,1);assert.equal(s.correct,1);assert.equal(s.blocked,0);
  assert.notDeepEqual([s.x,s.y],[4,3]);
}
const wait=E.advance(E.initial(),{prediction:1,label:0,confidence:.49},.5);
assert.deepEqual([wait.x,wait.y],[4,3]);assert.equal(wait.skipped,1);assert.equal(wait.wrong,0);
const wall=E.advance({...E.initial(),x:1,y:1},{prediction:0,label:0,confidence:1},0);
assert.equal(wall.blocked,1);assert.equal(wall.correct,1);assert.equal(wall.wrong,0);
assert.deepEqual([wall.x,wall.y],[1,1]);
assert.throws(()=>E.advance(E.initial(),{prediction:5,label:0,confidence:1},0));
if(fs.existsSync(__dirname+'/replay_data.js')){
  const ctx={window:{}};vm.runInNewContext(fs.readFileSync(__dirname+'/replay_data.js','utf8'),ctx);
  const data=ctx.window.MIND_MAZE_DATA;
  for(const [i,t] of [[0,0],[1,data.threshold]]){
    let s=E.initial();for(const trial of data.trials)s=E.advance(s,trial,t);
    for(const key of ['total','accepted','correct','wrong','skipped'])assert.equal(s[key],data.metrics.policies[i][key],key);
  }
  console.log('PASS: full real-data replay agrees with Python policy metrics for both policies');
}
console.log('PASS: four-direction moves, equality threshold, abstention, wall distinction and invalid input');
