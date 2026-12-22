import numpy as np

ROUND_MODES = ('AP_TRN', 'AP_TRN_ZERO', 'AP_RND', 'AP_RND_ZERO', 'AP_RND_INF', 'AP_RND_MIN_INF', 'AP_RND_CONV')
OVERFLOW_MODES = ('AP_WRAP', 'AP_SAT', 'AP_SAT_ZERO', 'AP_SAT_SYM', 'AP_WRAP_SM')


def _round_lsb(x, mode):
    """Round scaled values (units of LSB) to integers following Vitis HLS rounding modes."""
    if mode == 'AP_TRN':
        return np.floor(x)
    if mode == 'AP_TRN_ZERO':
        return np.trunc(x)
    if mode == 'AP_RND':
        return np.floor(x + 0.5)
    if mode == 'AP_RND_MIN_INF':
        return np.ceil(x - 0.5)
    if mode == 'AP_RND_ZERO':
        return np.where(x >= 0, np.ceil(x - 0.5), np.floor(x + 0.5))
    if mode == 'AP_RND_INF':
        return np.where(x >= 0, np.floor(x + 0.5), np.ceil(x - 0.5))
    if mode == 'AP_RND_CONV':
        return np.round(x)
    raise ValueError(f"Unsupported rounding mode: {mode}")


def _quantize(val, W, I, mode, overflow):
    """Quantize real values to ap_fixed<W, I, mode, overflow>, returning float64 values on the LSB grid."""
    F = W - I
    scale = 2.0 ** F
    lsb = _round_lsb(np.asarray(val, dtype=np.float64) * scale, mode)
    lo = -(2.0 ** (W - 1))
    hi = 2.0 ** (W - 1) - 1
    overflowed = (lsb < lo) | (lsb > hi)

    if overflow == 'AP_SAT':
        lsb = np.clip(lsb, lo, hi)
    elif overflow == 'AP_SAT_ZERO':
        lsb = np.where(overflowed, 0.0, lsb)
    elif overflow == 'AP_SAT_SYM':
        lsb = np.clip(lsb, -hi, hi)
    elif overflow == 'AP_WRAP_SM':
        mag = np.abs(lsb)
        sign = np.where(lsb < 0, -1.0, 1.0)
        lsb = sign * np.mod(mag, 2.0 ** (W - 1))
    elif overflow == 'AP_WRAP':
        lsb = np.mod(lsb - lo, 2.0 ** W) + lo
    else:
        raise ValueError(f"Unsupported overflow mode: {overflow}")
    return np.asarray(lsb / scale)


_UNSET = object()
_DEFAULT_MODE = 'AP_TRN'
_DEFAULT_OVERFLOW = 'AP_WRAP'
_MODE_ALIASES = {'AP_RND_CONVERGENT': 'AP_RND_CONV'}


def _check_modes(mode, overflow):
    mode = _MODE_ALIASES.get(mode, mode)
    if mode not in ROUND_MODES:
        raise ValueError(f"Unsupported rounding mode: {mode}")
    if overflow not in OVERFLOW_MODES:
        raise ValueError(f"Unsupported overflow mode: {overflow}")
    return mode, overflow


def _is_ap(x):
    return isinstance(x, _ApBase)


def _is_int(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def _real_array(data):
    arr = np.asarray(data.to_numpy() if _is_ap(data) else data)
    if np.iscomplexobj(arr):
        raise TypeError("complex data cannot be stored in a real ap_fixed; use ap_complex or .real")
    return arr.astype(np.float64)


def _complex_array(data):
    arr = np.asarray(data.to_numpy() if _is_ap(data) else data)
    return arr.astype(np.complex128)


def _resolve_args(W, I, val, mode, overflow, template, cplx=False):
    """Resolve the ap_fixed/ap_complex constructor forms into (W, I, data, mode, overflow)."""
    if template is None and _is_ap(W):
        # ap_fixed(t, data) / ap_fixed(t, dummy_I, data); a lone ap object is a value copy of itself
        template = W
        if val is _UNSET:
            val = W if I is _UNSET else I
        W = I = _UNSET
    elif W is not _UNSET and not _is_int(W):
        # ap_fixed(data) / ap_fixed(data, template=t)
        if val is _UNSET:
            val = W
        W = I = _UNSET

    infer = template is None and W is _UNSET and I is _UNSET and val is not _UNSET
    if val is _UNSET:
        val = 0.0

    if template is not None:
        base_W, base_I, base_mode, base_overflow = template.W, template.I, template.mode, template.overflow
    elif infer:
        base_W, base_I = _literal_type(val, cplx)
        base_mode, base_overflow = _DEFAULT_MODE, _DEFAULT_OVERFLOW
    else:
        base_W, base_I, base_mode, base_overflow = 16, 4, _DEFAULT_MODE, _DEFAULT_OVERFLOW

    W = base_W if W is _UNSET else int(W)
    I = base_I if I is _UNSET else int(I)
    mode = base_mode if mode is None else mode
    overflow = base_overflow if overflow is None else overflow
    mode, overflow = _check_modes(mode, overflow)
    if W < 1:
        raise ValueError(f"Word length W must be >= 1, got {W}")
    return W, I, val, mode, overflow


def _accum_bits(n):
    return int(np.ceil(np.log2(n))) if n > 1 else 0


def _inner_dim(x):
    shape = np.shape(x._value)
    return shape[-1] if len(shape) > 0 else 1


def _arith_type(kind, a, b, K=1):
    """Full-precision result word/integer length following Vitis HLS arithmetic promotion rules."""
    if kind in ('add', 'sub'):
        I = max(a.I, b.I) + 1
        F = max(a.F, b.F)
        return I + F, I
    if kind == 'div':
        I = a.I + b.F
        F = a.F + b.W
        return I + F, I
    extra = _accum_bits(K) if kind == 'matmul' else 0
    cross = 1 if (a._is_complex and b._is_complex) else 0
    return a.W + b.W + extra + cross, a.I + b.I + extra + cross


def _is_complex_operand(x):
    return x._is_complex if _is_ap(x) else np.iscomplexobj(x)


def _frac_bits(arr, max_frac=30):
    for f in range(max_frac + 1):
        if np.all(np.mod(arr * 2.0 ** f, 1.0) == 0):
            return f
    return max_frac


def _literal_type(x, cplx):
    """Smallest exact ap type for a plain Python/NumPy constant, so literals never wrap."""
    arr = np.asarray(x)
    parts = [arr.real, arr.imag] if cplx else [_real_array(arr)]
    finite = np.concatenate([np.abs(p[np.isfinite(p)]).ravel() for p in parts])
    maxabs = float(finite.max()) if finite.size else 0.0
    F = max(_frac_bits(p) for p in parts)
    I = max(1, int(np.floor(np.log2(maxabs))) + 2) if maxabs > 0 else 1
    return I + F, I


def _coerce(x, ref, cplx):
    if _is_ap(x):
        if cplx and not x._is_complex:
            return ap_complex(template=x, val=x.to_numpy())
        return x
    W, I = _literal_type(x, cplx)
    return (ap_complex if cplx else ap_fixed)(W, I, x, mode=_DEFAULT_MODE, overflow=_DEFAULT_OVERFLOW)


def _promote(a, b):
    ref = a if _is_ap(a) else b
    cplx = _is_complex_operand(a) or _is_complex_operand(b)
    return _coerce(a, ref, cplx), _coerce(b, ref, cplx)


def _ap_binary(kind, a, b, fn):
    a, b = _promote(a, b)
    K = _inner_dim(a) if kind == 'matmul' else 1
    W, I = _arith_type(kind, a, b, K)
    cls = ap_complex if a._is_complex else ap_fixed
    return cls(W, I, fn(a._value, b._value), mode=_DEFAULT_MODE, overflow=_DEFAULT_OVERFLOW)


def _ap_sum(x, axis=None, keepdims=False):
    n = x._value.size if axis is None else np.shape(x._value)[axis]
    extra = _accum_bits(n)
    value = np.sum(x._value, axis=axis, keepdims=keepdims)
    return type(x)(x.W + extra, x.I + extra, value, mode=_DEFAULT_MODE, overflow=_DEFAULT_OVERFLOW)


def _unwrap(x):
    return x.to_numpy() if _is_ap(x) else x


def _wrap_result(res, ref):
    if isinstance(res, tuple):
        return tuple(_wrap_result(r, ref) for r in res)
    if not isinstance(res, np.ndarray) or not np.issubdtype(res.dtype, np.number):
        return res
    if np.iscomplexobj(res):
        return ap_complex(template=ref, val=res)
    return ap_fixed(template=ref, val=res)


_BINARY_UFUNCS = {
    np.add: ('add', np.add),
    np.subtract: ('sub', np.subtract),
    np.multiply: ('mul', np.multiply),
    np.true_divide: ('div', np.true_divide),
    np.matmul: ('matmul', np.matmul),
}

_UNARY_UFUNCS = {
    np.negative: lambda x: -x,
    np.absolute: lambda x: abs(x),
}


class _ApBase:
    """Common behaviour of ap_fixed and ap_complex: quantization, typed assignment and NumPy interop."""
    _is_complex = False

    def __init__(self, W=_UNSET, I=_UNSET, val=_UNSET, mode=None, overflow=None, template=None):
        self.W, self.I, data, self.mode, self.overflow = _resolve_args(W, I, val, mode, overflow, template, self._is_complex)
        self._value = self._quantize_data(data)

    @property
    def F(self):
        return self.W - self.I

    @property
    def shape(self):
        return np.shape(self._value)

    @property
    def ndim(self):
        return self._value.ndim

    @property
    def size(self):
        return self._value.size

    @property
    def T(self):
        return self._new(self._value.T)

    def __len__(self):
        if self._value.ndim == 0:
            raise TypeError("len() of unsized object")
        return len(self._value)

    def __iter__(self):
        for v in self._value:
            yield self._new(v)

    def __repr__(self):
        return f"{type(self).__name__}<{self.W},{self.I},{self.mode},{self.overflow}>\n{self._value}"

    def _new(self, value):
        return type(self)(template=self, val=value)

    def _quantize_data(self, data):
        raise NotImplementedError

    def assign(self, val):
        """Quantizes val into this object's type (W, I, mode, overflow) and stores it in place."""
        self._value = self._quantize_data(val)
        return self

    def __ilshift__(self, other):
        return self.assign(other)

    def typedef(self, type_template):
        return type(type_template)(template=type_template, val=self)

    def cast(self, W, I, mode=None, overflow=None):
        return type(self)(W, I, self, mode=mode, overflow=overflow)

    def __call__(self, val, **kwargs):
        return type(self)(template=self, val=val, mode=kwargs.get('mode'), overflow=kwargs.get('overflow'))

    def to_numpy(self):
        return np.array(self._value, copy=True)

    def __array__(self, dtype=None, copy=None):
        return np.array(self._value, dtype=dtype)

    def __complex__(self):
        return complex(self._value)

    def item(self, *args):
        return self._value.item(*args)

    def __getitem__(self, key):
        return self._new(self._value[key])

    def __setitem__(self, key, value):
        self._value[key] = self._quantize_data(value)

    def reshape(self, *shape, order='C'):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return self._new(self._value.reshape(shape, order=order))

    def flatten(self, order='C'):
        return self._new(self._value.flatten(order=order))

    def squeeze(self, axis=None):
        return self._new(self._value.squeeze(axis=axis))

    def transpose(self, *axes):
        return self._new(self._value.transpose(*axes) if axes else self._value.T)

    def copy(self):
        return self._new(self._value)

    def conj(self):
        return self._new(np.conj(self._value))

    def conjugate(self):
        return self.conj()

    @property
    def real(self):
        return self

    @property
    def imag(self):
        return self._new(np.zeros_like(self._value))

    def sum(self, axis=None, keepdims=False):
        return _ap_sum(self, axis=axis, keepdims=keepdims)

    def matmul(self, other, out=None):
        res = self @ other
        if out is not None:
            out <<= res
            return out
        return res

    def __neg__(self):
        return type(self)(self.W + 1, self.I + 1, -self._value, mode=_DEFAULT_MODE, overflow=_DEFAULT_OVERFLOW)

    def __pos__(self):
        return self

    def __abs__(self):
        return ap_fixed(self.W + 1, self.I + 1, np.abs(self._value), mode=_DEFAULT_MODE, overflow=_DEFAULT_OVERFLOW)

    def __add__(self, other):
        return _ap_binary('add', self, other, np.add)

    def __radd__(self, other):
        return _ap_binary('add', other, self, np.add)

    def __sub__(self, other):
        return _ap_binary('sub', self, other, np.subtract)

    def __rsub__(self, other):
        return _ap_binary('sub', other, self, np.subtract)

    def __mul__(self, other):
        return _ap_binary('mul', self, other, np.multiply)

    def __rmul__(self, other):
        return _ap_binary('mul', other, self, np.multiply)

    def __truediv__(self, other):
        return _ap_binary('div', self, other, np.true_divide)

    def __rtruediv__(self, other):
        return _ap_binary('div', other, self, np.true_divide)

    def __matmul__(self, other):
        return _ap_binary('matmul', self, other, np.matmul)

    def __rmatmul__(self, other):
        return _ap_binary('matmul', other, self, np.matmul)

    def __iadd__(self, other):
        return self.assign(self + other)

    def __isub__(self, other):
        return self.assign(self - other)

    def __imul__(self, other):
        return self.assign(self * other)

    def __itruediv__(self, other):
        return self.assign(self / other)

    def __imatmul__(self, other):
        return self.assign(self @ other)

    def __eq__(self, other):
        return np.equal(self.to_numpy(), _unwrap(other))

    def __ne__(self, other):
        return np.not_equal(self.to_numpy(), _unwrap(other))

    def __lt__(self, other):
        return np.less(self.to_numpy(), _unwrap(other))

    def __le__(self, other):
        return np.less_equal(self.to_numpy(), _unwrap(other))

    def __gt__(self, other):
        return np.greater(self.to_numpy(), _unwrap(other))

    def __ge__(self, other):
        return np.greater_equal(self.to_numpy(), _unwrap(other))

    __hash__ = None

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != '__call__':
            return NotImplemented
        out = kwargs.pop('out', None)
        if out is not None:
            out = out[0] if isinstance(out, tuple) else out
            if not _is_ap(out):
                return NotImplemented
        if ufunc in _BINARY_UFUNCS and len(inputs) == 2 and not kwargs:
            kind, fn = _BINARY_UFUNCS[ufunc]
            res = _ap_binary(kind, inputs[0], inputs[1], fn)
        elif ufunc in _UNARY_UFUNCS and len(inputs) == 1 and _is_ap(inputs[0]) and not kwargs:
            res = _UNARY_UFUNCS[ufunc](inputs[0])
        else:
            raw = tuple(_unwrap(x) for x in inputs)
            res = _wrap_result(ufunc(*raw, **kwargs), self)
        if out is not None:
            return out.assign(res)
        return res

    def __array_function__(self, func, types, args, kwargs):
        if func in _ARRAY_FUNCTIONS:
            return _ARRAY_FUNCTIONS[func](*args, **kwargs)
        raw_args = tuple(_unwrap(a) for a in args)
        raw_kwargs = {k: _unwrap(v) for k, v in kwargs.items()}
        return _wrap_result(func(*raw_args, **raw_kwargs), self)


class ap_fixed(_ApBase):
    """Models Vitis HLS ap_fixed<W, I, mode, overflow> for real values (scalars, vectors, matrices)."""
    _is_complex = False

    def _quantize_data(self, data):
        return _quantize(_real_array(data), self.W, self.I, self.mode, self.overflow)

    def to_float(self):
        return np.array(self._value, dtype=np.float64, copy=True)

    def raw(self):
        return np.round(self._value * 2.0 ** self.F).astype(np.int64)

    def __float__(self):
        return float(self._value)


class ap_complex(_ApBase):
    """Models Vitis HLS std::complex<ap_fixed<W, I, mode, overflow>> (real and imag share one type)."""
    _is_complex = True

    def _quantize_data(self, data):
        arr = _complex_array(data)
        re = _quantize(arr.real, self.W, self.I, self.mode, self.overflow)
        im = _quantize(arr.imag, self.W, self.I, self.mode, self.overflow)
        return np.asarray(re + 1j * im)

    def to_complex(self):
        return np.array(self._value, dtype=np.complex128, copy=True)

    @property
    def real(self):
        return ap_fixed(self.W, self.I, self._value.real, mode=self.mode, overflow=self.overflow)

    @property
    def imag(self):
        return ap_fixed(self.W, self.I, self._value.imag, mode=self.mode, overflow=self.overflow)

    def raw(self):
        return {'real': self.real.raw(), 'imag': self.imag.raw()}


def _dot(a, b, out=None):
    return _ap_binary('matmul', a, b, np.matmul)


def _vdot(a, b):
    a, b = _promote(a, b)
    prod = _ap_binary('mul', a.conj().reshape(-1), b.reshape(-1), np.multiply)
    return _ap_sum(prod)


def _sum(a, axis=None, dtype=None, out=None, keepdims=False, **kwargs):
    if not _is_ap(a):
        return np.sum(a, axis=axis, keepdims=keepdims)
    return _ap_sum(a, axis=axis, keepdims=keepdims)


_ARRAY_FUNCTIONS = {
    np.dot: _dot,
    np.vdot: _vdot,
    np.sum: _sum,
}
