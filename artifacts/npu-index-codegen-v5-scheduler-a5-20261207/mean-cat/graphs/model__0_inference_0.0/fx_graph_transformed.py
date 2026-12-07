class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f16[199, 10, 6, 64]", arg1_1: "f16[199, 10, 10, 64]", arg2_1: "f16[199, 640]"):
        # File: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/profile_mean_cat.py:29 in eager_forward, code: a = aten.reshape.default(aten.mean.dim(x, [2]), [199, 640])
        mean: "f16[199, 10, 64]" = torch.ops.aten.mean.dim(arg0_1, [2]);  arg0_1 = None
        view: "f16[199, 640]" = torch.ops.aten.reshape.default(mean, [199, 640]);  mean = None

        # File: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/profile_mean_cat.py:30 in eager_forward, code: b = aten.reshape.default(aten.mean.dim(y, [2]), [199, 640])
        mean_1: "f16[199, 10, 64]" = torch.ops.aten.mean.dim(arg1_1, [2]);  arg1_1 = None
        view_1: "f16[199, 640]" = torch.ops.aten.reshape.default(mean_1, [199, 640]);  mean_1 = None

        # File: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/profile_mean_cat.py:31 in eager_forward, code: return a, b, aten.cat.default([pad, a, b, pad, pad], 1)
        cat: "f16[199, 3200]" = torch.ops.aten.cat.default([arg2_1, view, view_1, arg2_1, arg2_1], 1);  arg2_1 = None
        return (view, view_1, cat)
