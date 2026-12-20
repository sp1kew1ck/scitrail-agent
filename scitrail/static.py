"""Source-derived checks for branch choices and paper claims in the pinned adapters.

These are deliberately bounded static checks, not observations of a forward pass.
The scorer and its reference values are independent of this module.
"""

import ast
from functools import cached_property

from .bench import nano_probe, parse_argparse


class StaticChecks:
    def __init__(self, index):
        self.index = index
        self.case = index.case

    @cached_property
    def args(self):
        return nano_probe(self.case) if self.case.family == "nano" else parse_argparse(self.case)

    def symbol(self, path, *names):
        node = ast.parse("\n".join(self.index.lines[path]))
        for name in names:
            node = next(part for part in node.body if getattr(part, "name", None) == name)
        return ast.unparse(node)

    def snippets(self, needles):
        return self.index.search(needles, include_local=False)

    @cached_property
    def checks(self):
        family = self.case.family
        if family == "wlm":
            # Resolve the selected constructor from the same argparse declarations as the entry point.
            entry = ast.parse("\n".join(self.index.lines["main.py"]))
            branch = next(node for node in entry.body if isinstance(node, ast.If)
                          and ast.unparse(node.test) == "args.model == 'Transformer'"
                          and any(isinstance(s, ast.Assign) and ast.unparse(s.targets[0]) == "model"
                                  for s in node.body))
            transformer = self.args["model"] == ast.literal_eval(branch.test.comparators[0])
            assignments = branch.body if transformer else branch.orelse
            call = next(s.value.func.value for s in assignments if isinstance(s, ast.Assign)
                        and ast.unparse(s.targets[0]) == "model")
            model = call.func.id
            forward = self.symbol("model.py", model, "forward")
            init = self.symbol("model.py", model, "__init__")
            masked = "mask=self.src_mask" in forward and "_generate_square_subsequent_mask" in forward
            tied = "self.decoder.weight = self.encoder.weight" in init and self.args["tied"]
            checks = {
                "model": model,
                "forward": "causal_attention" if masked else "recurrent",
                "loop": "AdamW" if self.args["use_optimizer"] else "manual_sgd",
                "method": ["active" if masked else "inactive", "active" if tied else "inactive"],
            }
            if "view(bsz, -1).t()" in self.symbol("main.py", "batchify"):
                checks["batch"] = "time,batch"
            return checks
        if family == "nano":
            attention = self.symbol("model.py", "CausalSelfAttention", "forward")
            init = self.symbol("model.py", "GPT", "__init__")
            masked = "is_causal=True" in attention and "masked_fill(" in attention
            tied = "self.transformer.wte.weight = self.lm_head.weight" in init
            batch_source = self.symbol("train.py", "get_batch")
            batch = ast.parse(batch_source)
            readers = {n.func.attr for n in ast.walk(batch) if isinstance(n, ast.Call)
                       and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
                       and n.func.value.id == "np" and n.args and any(
                           isinstance(a, ast.Constant) and a.value == "train.bin" for a in ast.walk(n.args[0])
                       )}
            checks = {"method": ["active" if masked else "unclear", "active" if tied else "unclear"]}
            if len(readers) == 1:
                checks["data"] = next(iter(readers))
            if "torch.stack(" in batch_source and "for i in ix" in batch_source:
                checks["batch"] = "batch,time"
            return checks
        init = self.symbol("examples/gcn.py", "GCN", "__init__")
        operator = "torch_geometric/nn/conv/gcn_conv.py"
        forward = self.symbol(operator, "GCNConv", "forward")
        normalizes = "normalize=not args.use_gdc" in init and "if self.normalize:" in forward
        checks = {
            "method": ["active" if "self.propagate(" in forward else "unclear",
                       ("inactive" if self.args["use_gdc"] else "active") if normalizes else "unclear"],
        }
        if any("node features" in line and r"|\mathcal{V}|" in line for line in self.index.lines[operator]):
            checks["batch"] = "nodes,features"
        script = "\n".join(self.index.lines["examples/gcn.py"])
        if self.args["use_gdc"] and "if args.use_gdc:" in script and "data = transform(data)" in script and "transform = T.GDC(" in script:
            checks["preprocess"] = "GDC"
        elif not self.args["use_gdc"] and "transform=T.NormalizeFeatures()" in script:
            checks["preprocess"] = "NormalizeFeatures"
        return checks

    def context(self, key):
        if self.case.family == "wlm" and key in {"model", "forward", "method", "loop"}:
            return {k: self.args[k] for k in ("model", "use_optimizer", "tied", "emsize", "nhid")}
        if self.case.family == "pyg" and key in {"preprocess", "method"}:
            return {"use_gdc": self.args["use_gdc"]}
        return {}

    def evidence_rules(self, key):
        family = self.case.family
        if key == "forward":
            if family == "wlm":
                return (("mask=self.src_mask",) if self.args["model"] == "Transformer" else ("self.rnn(",),)
            return (("is_causal=True", "masked_fill("),) if family == "nano" else (("self.conv1(", "self.propagate("),)
        if key == "method":
            if family == "wlm":
                if self.args["model"] == "Transformer":
                    return (("mask=self.src_mask",), ("self.input_emb = nn.Embedding", "self.decoder = nn.Linear"))
                return (("self.rnn(",), ("self.decoder.weight = self.encoder.weight",))
            if family == "nano":
                return (("is_causal=True", "masked_fill("), ("self.transformer.wte.weight =",))
            return (("self.propagate(",), ("normalize=not args.use_gdc",))
        if key == "data" and family == "nano":
            return (("data = np.memmap(",),)
        if key == "preprocess" and family == "pyg":
            return (("transform = T.GDC(",), ("data = transform(data)",)) if self.args["use_gdc"] else (
                ("transform=T.NormalizeFeatures()",),
            )
        if key == "batch":
            return {
                "nano": (("torch.stack(",),),
                "wlm": ((".t().contiguous()",),),
                "pyg": (("Shapes:", "node features"),),
            }[family]
        if key == "loop" and family == "wlm":
            return (("torch.optim.AdamW",) if self.args["use_optimizer"] else ("p.data.add_",),)
        return ()
