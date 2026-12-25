"""The example that runs through the guide: 1,797 handwritten digits of 8 by 8 dots and a net with 2,410 numbers."""
import jax, jax.numpy as jnp
from sklearn.datasets import load_digits


def data():
    d = load_digits()
    x, y = jnp.asarray(d.data / 16.0, jnp.float32), jnp.asarray(d.target)
    order = jax.random.permutation(jax.random.key(0), len(x))
    x, y = x[order], y[order]
    return x[:1437], y[:1437], x[1437:], y[1437:]


def init(key):
    a, b = jax.random.split(key)
    return {"inp": {"w": jax.random.normal(a, (64, 32)) / 8, "b": jnp.zeros(32)},
            "out": {"w": jax.random.normal(b, (32, 10)) / 6, "b": jnp.zeros(10)}}


def predict(params, x):
    h = jax.nn.relu(x @ params["inp"]["w"] + params["inp"]["b"])
    return h @ params["out"]["w"] + params["out"]["b"]


def loss(params, x, y):
    logp = jax.nn.log_softmax(predict(params, x))
    return -jnp.mean(jnp.take_along_axis(logp, y[:, None], axis=1))


@jax.jit
def step(params, x, y, lr=0.5):
    value, grads = jax.value_and_grad(loss)(params, x, y)
    return jax.tree.map(lambda p, g: p - lr * g, params, grads), value


def train(params, epochs=20, batch=64):
    x, y, xt, yt = data()
    for e in range(epochs):
        order = jax.random.permutation(jax.random.key(e + 1), len(x))
        for i in range(0, len(x) - batch + 1, batch):
            pick = order[i:i + batch]
            params, value = step(params, x[pick], y[pick])
    return params


def accuracy(params, x, y):
    return jnp.mean(jnp.argmax(predict(params, x), axis=1) == y)


if __name__ == "__main__":
    x, y, xt, yt = data()
    params = init(jax.random.key(42))
    print(f"before  loss {loss(params, xt, yt):.3f}  accuracy {accuracy(params, xt, yt):.3f}")
    params = train(params)
    print(f"after   loss {loss(params, xt, yt):.3f}  accuracy {accuracy(params, xt, yt):.3f}")
