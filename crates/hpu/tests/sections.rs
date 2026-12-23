//! Exercise graph partitioning with a device-backed graph. No custom kernel library is required.
use hpu::{DType, Device, Graph};

#[test]
#[ignore = "requires an idle Gaudi2"]
fn split_preserves_bindings_aliases_and_activation_lifetimes() -> hpu::Result<()> {
    let device = Device::acquire()?;
    let mut g = Graph::new(&device);
    let state = g.external("state", DType::BF16, &[128])?;
    let updated = g.updated(state, "updated")?;
    g.node("update", &[state], &[updated], &[])?;
    let mut input = updated;
    for layer in 0..4 {
        g.boundary();
        let weight = g.external(&format!("weight.{layer}"), DType::BF16, &[128])?;
        let output = if layer == 3 {
            g.external("result", DType::BF16, &[128])?
        } else {
            g.internal(&format!("hidden.{layer}"), DType::BF16, &[128])?
        };
        g.node("transform", &[input, weight], &[output], &[u8::from(layer == 3)])?;
        input = output;
    }
    let parts = g.sections()?;
    assert_eq!(parts.len(), 5);
    assert_eq!(parts[0].bindings, ["state"]);
    assert_eq!(parts[1].bindings[0], "state");
    assert_eq!(parts[1].signature, parts[2].signature);
    assert_eq!(parts[2].signature, parts[3].signature);
    assert_ne!(parts[3].signature, parts[4].signature);
    for layer in 1..=4 {
        let names = &parts[layer].bindings;
        assert_eq!(names[1], format!("weight.{}", layer - 1));
        assert_ne!(names[0], names[2]);
        if layer > 1 {
            assert_eq!(names[0], parts[layer - 1].bindings[2]);
        }
    }
    assert_eq!(parts[1].bindings[2], parts[3].bindings[2]);
    assert_eq!(parts[4].bindings[2], "result");
    Ok(())
}
