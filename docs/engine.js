/* Pure replay mechanics. Labels are for scoring only, never movement decisions. */
(function(root) {
  'use strict';
  const GRID = [
    '#############',
    '#.....#....E#',
    '#.##..#.#...#',
    '#...S.#.#.#.#',
    '#.##......#.#',
    '#....##.#...#',
    '#.#.....#.#.#',
    '#...........#',
    '#############'
  ];
  const DELTAS = [[-1,0],[1,0],[0,-1],[0,1]];
  const DIRECTIONS = ['Left','Right','Up','Down'];
  function initial() {
    return {x:4,y:3,total:0,accepted:0,correct:0,wrong:0,skipped:0,blocked:0,visits:0,last:'Ready',trail:[[4,3]]};
  }
  function advance(previous, trial, threshold) {
    if (!Number.isInteger(trial.prediction) || trial.prediction < 0 || trial.prediction > 3 ||
        !Number.isInteger(trial.label) || trial.label < 0 || trial.label > 3 ||
        !Number.isFinite(trial.confidence) || trial.confidence < 0 || trial.confidence > 1)
      throw new Error('Invalid prediction record');
    const s = {...previous, trail:previous.trail.slice(), total:previous.total+1};
    if (trial.confidence < threshold) {
      s.skipped++; s.last='Wait · low confidence'; return s;
    }
    s.accepted++;
    if (trial.prediction === trial.label) s.correct++; else s.wrong++;
    const [dx,dy] = DELTAS[trial.prediction];
    const x=s.x+dx, y=s.y+dy;
    if (GRID[y]?.[x] && GRID[y][x] !== '#') {
      s.x=x; s.y=y; s.trail.push([x,y]);
      if (GRID[y][x] === 'E') s.visits++;
      s.last=DIRECTIONS[trial.prediction]+' · '+(trial.prediction===trial.label?'correct command':'wrong command');
    } else {
      s.blocked++; s.last=DIRECTIONS[trial.prediction]+' · wall blocked movement';
    }
    return s;
  }
  const api={GRID,DELTAS,DIRECTIONS,initial,advance};
  root.MazeEngine=api;
  if (typeof module!=='undefined') module.exports=api;
})(typeof window!=='undefined'?window:globalThis);
