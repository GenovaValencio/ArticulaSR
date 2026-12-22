const assert = require("assert");
const Pose = require("../app/static/pose.js");
const rad = (d) => (d * Math.PI) / 180;

function matmul(A, B) {
  const C = [[0,0,0],[0,0,0],[0,0,0]];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) C[i][j] += A[i][k] * B[k][j];
  return C;
}
function build(yawDeg, pitchDeg, rollDeg) {
  const y = rad(yawDeg), p = rad(pitchDeg), r = rad(rollDeg);
  const Rx = [[1,0,0],[0,Math.cos(p),-Math.sin(p)],[0,Math.sin(p),Math.cos(p)]];
  const Ry = [[Math.cos(y),0,Math.sin(y)],[0,1,0],[-Math.sin(y),0,Math.cos(y)]];
  const Rz = [[Math.cos(r),-Math.sin(r),0],[Math.sin(r),Math.cos(r),0],[0,0,1]];
  return matmul(Rz, matmul(Ry, Rx));
}
function rowMajor(R, t = [-0.37, 22.7, -48.5]) {
  return [R[0][0],R[0][1],R[0][2],t[0], R[1][0],R[1][1],R[1][2],t[1], R[2][0],R[2][1],R[2][2],t[2], 0,0,0,1];
}
function colMajor(R, t = [-0.37, 22.7, -48.5]) {
  return [R[0][0],R[1][0],R[2][0],0, R[0][1],R[1][1],R[2][1],0, R[0][2],R[1][2],R[2][2],0, t[0],t[1],t[2],1];
}

const cases = [[0,0,0],[10,5,-3],[-20,15,4],[30,-10,0],[0,-25,8]];
for (const [yaw, pitch, roll] of cases) {
  const R = build(yaw, pitch, roll);
  for (const [name, fn] of [["row-major", rowMajor], ["col-major", colMajor]]) {
    const a = Pose.headAngles(new Float32Array(fn(R)));
    assert(Math.abs(a.yaw - yaw) < 0.01 && Math.abs(a.pitch - pitch) < 0.01 && Math.abs(a.roll - roll) < 0.01,
      `${name} gagal untuk ${[yaw,pitch,roll]}: dapat ${JSON.stringify(a)}`);
  }
}
assert(Pose.isFacing(Pose.headAngles(rowMajor(build(0,0,0)))));
assert(Pose.isFacing(Pose.headAngles(rowMajor(build(20,-15,0)))));
assert(!Pose.isFacing(Pose.headAngles(rowMajor(build(40,0,0)))));
assert(!Pose.isFacing(Pose.headAngles(rowMajor(build(0,35,0)))));
assert.throws(() => Pose.headAngles([1,2,3]));
console.log("pose.js: semua tes lolos (row-major dan column-major)");
