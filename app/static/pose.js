(function (root) {
  var EPS = 1e-6;

  function rotation(data) {
    var d = Array.prototype.slice.call(data);
    if (d.length !== 16) throw new Error("Matriks harus berisi 16 angka");
    var rowMajor = Math.abs(d[12]) < EPS && Math.abs(d[13]) < EPS &&
                   Math.abs(d[14]) < EPS && Math.abs(d[15] - 1) < EPS;
    return function (r, c) { return rowMajor ? d[r * 4 + c] : d[c * 4 + r]; };
  }

  /* R = Rz(roll) * Ry(yaw) * Rx(pitch); hasil dalam derajat */
  function headAngles(data) {
    var R = rotation(data), deg = 180 / Math.PI;
    var pitch = Math.atan2(R(2, 1), R(2, 2));
    var yaw = Math.atan2(-R(2, 0), Math.sqrt(R(2, 1) * R(2, 1) + R(2, 2) * R(2, 2)));
    var roll = Math.atan2(R(1, 0), R(0, 0));
    return { yaw: yaw * deg, pitch: pitch * deg, roll: roll * deg };
  }

  /* "Menghadap kamera" = kepala menoleh/menunduk tidak lebih dari batas. Ini PROKSI, bukan pelacakan mata. */
  function isFacing(a, maxYaw, maxPitch) {
    maxYaw = maxYaw == null ? 25 : maxYaw;
    maxPitch = maxPitch == null ? 25 : maxPitch;
    return Math.abs(a.yaw) <= maxYaw && Math.abs(a.pitch) <= maxPitch;
  }

  var api = { headAngles: headAngles, isFacing: isFacing };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Pose = api;
})(typeof window !== "undefined" ? window : globalThis);
