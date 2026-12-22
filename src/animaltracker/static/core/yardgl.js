/* ============================================================================
   core/yardgl.js — paints the yard page's one picture with WebGL.

   Five things are painted, in yard units (the camera's picture taken as 2688
   wide, see yard_film.py), each a rectangle with a program of its own:

     ground   the empty yard at night, already graded by the server
     pool     the light a visitor carries: the empty yard around it as it
              looked at that hour, fading out into the ground
     prints   the tracks of the one that was picked
     animal   the visitor itself, out of its cell in the view's film: colours
              in the film's upper half, how much of it is animal in the lower
     whole    the picked visitor's full clip, spreading over the yard

   Night pictures are turned from grey to moonlight and brightened around the
   animal; day pictures keep their colours. That sum stands in `graded` below
   and, for the ground, in yard_film.night_ground: change both or neither.

   PUBLIC API
     painter(canvas) -> null when the browser has no WebGL 2, else
       { begin(cam, vw, vh, rim), draw(program, texture, rect, uniforms),
         size(w, h, topShare), texture(source?), put(texture, source),
         smooth(texture), free(texture), rebuild(), lost(), destroy() }
   ========================================================================= */

var VERTEX = '#version 300 es\n' +
  'in vec2 p;uniform vec4 uQ;uniform vec3 uCam;uniform vec2 uView;out vec2 w;out vec2 q;\n' +
  'void main(){q=p;w=uQ.xy+p*uQ.zw;vec2 s=(w-uCam.xy)*uCam.z/uView*2.;gl_Position=vec4(s.x,-s.y,0.,1.);}';

var HEAD = [
  '#version 300 es',
  'precision highp float;',
  'in vec2 w;in vec2 q;out vec4 o;',
  'uniform float uA;uniform float uNight;uniform vec3 uGain;uniform vec4 uSpot;uniform float uEx;',
  'uniform vec2 uWH;uniform float uRim;',
  'const vec3 LO=vec3(7.,9.,13.)/255.;const vec3 HI=vec3(203.,212.,222.)/255.;',
  'float lum(vec3 c){return dot(c,vec3(.299,.587,.114));}',
  'vec3 graded(vec3 c){',
  '  if(uNight>.5){',
  '    vec2 d=w-uSpot.xy;',
  '    float l=clamp(lum(c)*(1.+uSpot.w*exp(-dot(d,d)/(uSpot.z*uSpot.z))),0.,1.);',
  '    return LO+(HI-LO)*pow(l,1.85)*uEx;',
  '  }',
  '  c=clamp(c*uGain,0.,1.);float l=lum(c);c=clamp(l+(c-l)*1.18,0.,1.);',
  '  return c+(c*c*(3.-2.*c)-c)*.45;',
  '}',
  /* The picture ends softly where its edge is in view. */
  'float edge(){vec2 e=min(w,uWH-w);return mix(1.,smoothstep(0.,130.,e.x)*smoothstep(0.,110.,e.y),uRim);}',
  'bool outside(){return w.x<0.||w.y<0.||w.x>uWH.x||w.y>uWH.y;}',
  ''
].join('\n');

var PROGRAMS = {
  ground: 'uniform sampler2D uT;uniform float uDim;' +
    'void main(){float a=uA*edge();o=vec4(texture(uT,q).rgb*uDim*a,a);}',

  pool: 'uniform sampler2D uT;uniform vec4 uCrop;uniform vec4 uBox;uniform float uR;' +
    'void main(){if(outside())discard;' +
    'vec2 d=max(abs(w-uBox.xy)-uBox.zw,0.);float k=clamp(1.-length(d*vec2(1.,1.15))/uR,0.,1.);' +
    'k=k*k*(3.-2.*k)*uA*edge();o=vec4(graded(texture(uT,(w-uCrop.xy)/uCrop.zw).rgb)*k,k);}',

  /* Red: a print. Green: when it was made, 0..1 of the way. */
  prints: 'uniform sampler2D uT;uniform float uNow;' +
    'void main(){vec2 t=texture(uT,q).rg;float g=t.g/max(t.r,.02);' +
    'float a=smoothstep(.25,.75,t.r)*(g<=uNow+.004?.66:.26)*uA*edge();o=vec4(vec3(.03,.035,.05)*a,a);}',

  animal: 'uniform sampler2D uT;uniform vec4 uCell;' +
    'void main(){if(outside())discard;' +
    'vec2 t=uCell.xy+clamp(q,vec2(.004),vec2(.996))*uCell.zw;' +
    'float k=smoothstep(.06,.94,texture(uT,t+vec2(0.,.5)).g)*uA*edge();' +
    'o=vec4(graded(texture(uT,t).rgb)*k,k);}',

  whole: 'uniform sampler2D uT;uniform vec3 uRev;uniform float uTop;' +
    'float hash(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5);}' +
    'float cloud(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);' +
    'return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x),f.y);}' +
    'void main(){float d=length((w-uRev.xy)*vec2(1.,1.15))+(cloud(w/230.)-.5)*220.;' +
    'float k=(1.-smoothstep(uRev.z-380.,uRev.z,d))*uA*edge();if(k<=0.)discard;' +
    'vec2 t=vec2(w.x/uWH.x,uTop+(1.-uTop)*w.y/uWH.y);o=vec4(graded(texture(uT,t).rgb)*k,k);}'
};

export function painter(canvas) {
  var g = null;
  try {
    g = canvas.getContext('webgl2', { alpha: false, antialias: false, powerPreference: 'high-performance' });
  } catch (e) { g = null; }
  if (!g) return null;

  var programs = {};
  var cam = [0, 0, 1];
  var view = [1, 1];
  var rim = 0;
  var world = [2688, 1370];
  var top = 0;

  function shader(type, source) {
    var s = g.createShader(type);
    g.shaderSource(s, source);
    g.compileShader(s);
    if (!g.getShaderParameter(s, g.COMPILE_STATUS) && !g.isContextLost()) {
      throw new Error(g.getShaderInfoLog(s) || 'A shader did not compile');
    }
    return s;
  }

  function rebuild() {
    programs = {};
    Object.keys(PROGRAMS).forEach(function (name) {
      var p = g.createProgram();
      g.attachShader(p, shader(g.VERTEX_SHADER, VERTEX));
      g.attachShader(p, shader(g.FRAGMENT_SHADER, HEAD + PROGRAMS[name]));
      g.bindAttribLocation(p, 0, 'p');
      g.linkProgram(p);
      var uniforms = {};
      var count = g.getProgramParameter(p, g.ACTIVE_UNIFORMS) || 0;
      for (var i = 0; i < count; i++) {
        var info = g.getActiveUniform(p, i);
        if (info) uniforms[info.name] = { at: g.getUniformLocation(p, info.name), type: info.type };
      }
      programs[name] = { program: p, uniforms: uniforms };
    });
    g.bindBuffer(g.ARRAY_BUFFER, g.createBuffer());
    g.bufferData(g.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), g.STATIC_DRAW);
    g.enableVertexAttribArray(0);
    g.vertexAttribPointer(0, 2, g.FLOAT, false, 0, 0);
    g.enable(g.BLEND);
    g.blendFunc(g.ONE, g.ONE_MINUS_SRC_ALPHA);
  }

  function set(uniform, value) {
    if (uniform.type === g.FLOAT) g.uniform1f(uniform.at, value);
    else if (uniform.type === g.FLOAT_VEC2) g.uniform2fv(uniform.at, value);
    else if (uniform.type === g.FLOAT_VEC3) g.uniform3fv(uniform.at, value);
    else if (uniform.type === g.FLOAT_VEC4) g.uniform4fv(uniform.at, value);
  }

  rebuild();

  return {
    rebuild: rebuild,
    lost: function () { return g.isContextLost(); },

    size: function (w, h, topShare) { world = [w, h]; top = topShare; },

    /** A texture of a picture, a video or a canvas; an empty one without. */
    texture: function (source) {
      var t = g.createTexture();
      g.bindTexture(g.TEXTURE_2D, t);
      g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_S, g.CLAMP_TO_EDGE);
      g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_T, g.CLAMP_TO_EDGE);
      g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MIN_FILTER, g.LINEAR);
      g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MAG_FILTER, g.LINEAR);
      if (source) g.texImage2D(g.TEXTURE_2D, 0, g.RGBA, g.RGBA, g.UNSIGNED_BYTE, source);
      else g.texImage2D(g.TEXTURE_2D, 0, g.RGBA, 1, 1, 0, g.RGBA, g.UNSIGNED_BYTE, new Uint8Array(4));
      return t;
    },

    put: function (texture, source) {
      g.bindTexture(g.TEXTURE_2D, texture);
      g.texImage2D(g.TEXTURE_2D, 0, g.RGBA, g.RGBA, g.UNSIGNED_BYTE, source);
    },

    /** For one shown much smaller than it is: the ground, on a phone. */
    smooth: function (texture) {
      g.bindTexture(g.TEXTURE_2D, texture);
      g.generateMipmap(g.TEXTURE_2D);
      g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MIN_FILTER, g.LINEAR_MIPMAP_LINEAR);
    },

    free: function (texture) { if (texture) g.deleteTexture(texture); },

    begin: function (c, vw, vh, r) {
      cam = [c.x, c.y, c.s];
      view = [vw, vh];
      rim = r;
      g.viewport(0, 0, canvas.width, canvas.height);
      g.clearColor(10 / 255, 11 / 255, 15 / 255, 1);
      g.clear(g.COLOR_BUFFER_BIT);
    },

    draw: function (name, texture, rect, values) {
      var p = programs[name];
      if (!p || !texture) return;
      g.useProgram(p.program);
      g.bindTexture(g.TEXTURE_2D, texture);
      var all = Object.assign({ uQ: rect, uCam: cam, uView: view, uRim: rim, uWH: world, uTop: top }, values);
      for (var k in all) {
        if (p.uniforms[k]) set(p.uniforms[k], all[k]);
      }
      g.drawArrays(g.TRIANGLE_STRIP, 0, 4);
    },

    destroy: function () {
      var ext = g.getExtension('WEBGL_lose_context');
      if (ext) ext.loseContext();
    }
  };
}
