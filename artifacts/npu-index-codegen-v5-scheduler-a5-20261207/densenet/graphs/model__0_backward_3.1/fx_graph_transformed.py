class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[128, 144, 16, 16]", primals_2: "f32[144]", primals_3: "f32[144]", primals_4: "f32[144]", primals_6: "f32[32, 144, 1, 1]", primals_7: "f32[32]", primals_8: "f32[32]", primals_9: "f32[32]", primals_11: "f32[16, 32, 3, 3]", primals_12: "f32[160]", primals_13: "f32[160]", primals_14: "f32[160]", primals_16: "f32[80, 160, 1, 1]", primals_17: "f32[80]", primals_18: "f32[80]", primals_19: "f32[80]", primals_21: "f32[32, 80, 1, 1]", primals_22: "f32[32]", primals_23: "f32[32]", primals_24: "f32[32]", primals_26: "f32[16, 32, 3, 3]", primals_27: "f32[96]", primals_28: "f32[96]", primals_29: "f32[96]", primals_31: "f32[32, 96, 1, 1]", primals_32: "f32[32]", primals_33: "f32[32]", primals_34: "f32[32]", primals_36: "f32[16, 32, 3, 3]", primals_37: "f32[112]", primals_38: "f32[112]", primals_39: "f32[112]", primals_41: "f32[32, 112, 1, 1]", primals_42: "f32[32]", primals_43: "f32[32]", primals_44: "f32[32]", primals_46: "f32[16, 32, 3, 3]", primals_47: "f32[128]", primals_48: "f32[128]", primals_49: "f32[128]", primals_51: "f32[32, 128, 1, 1]", primals_52: "f32[32]", primals_53: "f32[32]", primals_54: "f32[32]", primals_56: "f32[16, 32, 3, 3]", primals_57: "f32[144]", primals_58: "f32[144]", primals_59: "f32[144]", primals_61: "f32[32, 144, 1, 1]", primals_62: "f32[32]", primals_63: "f32[32]", primals_64: "f32[32]", primals_66: "f32[16, 32, 3, 3]", primals_67: "f32[160]", primals_68: "f32[160]", primals_69: "f32[160]", primals_71: "f32[32, 160, 1, 1]", primals_72: "f32[32]", primals_73: "f32[32]", primals_74: "f32[32]", primals_76: "f32[16, 32, 3, 3]", primals_77: "f32[176]", primals_78: "f32[176]", primals_79: "f32[176]", primals_81: "f32[88, 176, 1, 1]", primals_82: "f32[88]", primals_83: "f32[88]", primals_84: "f32[88]", primals_86: "f32[32, 88, 1, 1]", primals_87: "f32[32]", primals_88: "f32[32]", primals_89: "f32[32]", primals_91: "f32[16, 32, 3, 3]", relu: "f32[128, 144, 16, 16]", convolution: "f32[128, 32, 16, 16]", relu_1: "f32[128, 32, 16, 16]", cat: "f32[128, 160, 16, 16]", relu_2: "f32[128, 160, 16, 16]", convolution_2: "f32[128, 80, 16, 16]", avg_pool2d: "f32[128, 80, 8, 8]", relu_3: "f32[128, 80, 8, 8]", convolution_3: "f32[128, 32, 8, 8]", relu_4: "f32[128, 32, 8, 8]", cat_1: "f32[128, 96, 8, 8]", relu_5: "f32[128, 96, 8, 8]", convolution_5: "f32[128, 32, 8, 8]", relu_6: "f32[128, 32, 8, 8]", cat_2: "f32[128, 112, 8, 8]", relu_7: "f32[128, 112, 8, 8]", convolution_7: "f32[128, 32, 8, 8]", relu_8: "f32[128, 32, 8, 8]", cat_3: "f32[128, 128, 8, 8]", relu_9: "f32[128, 128, 8, 8]", convolution_9: "f32[128, 32, 8, 8]", relu_10: "f32[128, 32, 8, 8]", cat_4: "f32[128, 144, 8, 8]", relu_11: "f32[128, 144, 8, 8]", convolution_11: "f32[128, 32, 8, 8]", relu_12: "f32[128, 32, 8, 8]", cat_5: "f32[128, 160, 8, 8]", relu_13: "f32[128, 160, 8, 8]", convolution_13: "f32[128, 32, 8, 8]", relu_14: "f32[128, 32, 8, 8]", cat_6: "f32[128, 176, 8, 8]", relu_15: "f32[128, 176, 8, 8]", convolution_15: "f32[128, 88, 8, 8]", avg_pool2d_1: "f32[128, 88, 4, 4]", relu_16: "f32[128, 88, 4, 4]", convolution_16: "f32[128, 32, 4, 4]", relu_17: "f32[128, 32, 4, 4]", tangents_1: "f32[128, 104, 4, 4]"):
        # File: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/repro_model_y4.py:18 in forward, code: return torch.cat([self.branch(x), x], dim=1)
        slice_1: "f32[128, 16, 4, 4]" = torch.ops.aten.slice.Tensor(tangents_1, 1, 0, 16)
        slice_2: "f32[128, 88, 4, 4]" = torch.ops.aten.slice.Tensor(tangents_1, 1, 16, 104);  tangents_1 = None
        convolution_backward = torch.ops.aten.convolution_backward.default(slice_1, relu_17, primals_91, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]);  slice_1 = primals_91 = None
        getitem: "f32[128, 32, 4, 4]" = convolution_backward[0]
        getitem_1: "f32[16, 32, 3, 3]" = convolution_backward[1];  convolution_backward = None
        le: "b8[128, 32, 4, 4]" = torch.ops.aten.le.Scalar(relu_17, 0);  relu_17 = None
        full_default: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='npu', index=0), pin_memory = False)
        where: "f32[128, 32, 4, 4]" = torch.ops.aten.where.self(le, full_default, getitem);  le = getitem = None
        add_34: "f32[32]" = torch.ops.aten.add.Tensor(primals_88, 1e-05);  primals_88 = None
        rsqrt: "f32[32]" = torch.ops.aten.rsqrt.default(add_34);  add_34 = None
        unsqueeze_144: "f32[1, 32]" = torch.ops.aten.unsqueeze.default(primals_87, 0);  primals_87 = None
        unsqueeze_145: "f32[1, 32, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_144, 2);  unsqueeze_144 = None
        unsqueeze_146: "f32[1, 32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_145, 3);  unsqueeze_145 = None
        sum_1: "f32[32]" = torch.ops.aten.sum.dim_IntList(where, [0, 2, 3])
        sub_18: "f32[128, 32, 4, 4]" = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_146);  convolution_16 = unsqueeze_146 = None
        mul_54: "f32[128, 32, 4, 4]" = torch.ops.aten.mul.Tensor(where, sub_18);  sub_18 = None
        sum_2: "f32[32]" = torch.ops.aten.sum.dim_IntList(mul_54, [0, 2, 3]);  mul_54 = None
        mul_59: "f32[32]" = torch.ops.aten.mul.Tensor(rsqrt, primals_89);  primals_89 = None
        unsqueeze_153: "f32[1, 32]" = torch.ops.aten.unsqueeze.default(mul_59, 0);  mul_59 = None
        unsqueeze_154: "f32[1, 32, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_153, 2);  unsqueeze_153 = None
        unsqueeze_155: "f32[1, 32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_154, 3);  unsqueeze_154 = None
        mul_60: "f32[128, 32, 4, 4]" = torch.ops.aten.mul.Tensor(where, unsqueeze_155);  where = unsqueeze_155 = None
        mul_61: "f32[32]" = torch.ops.aten.mul.Tensor(sum_2, rsqrt);  sum_2 = rsqrt = None
        convolution_backward_1 = torch.ops.aten.convolution_backward.default(mul_60, relu_16, primals_86, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_60 = primals_86 = None
        getitem_3: "f32[128, 88, 4, 4]" = convolution_backward_1[0]
        getitem_4: "f32[32, 88, 1, 1]" = convolution_backward_1[1];  convolution_backward_1 = None
        le_1: "b8[128, 88, 4, 4]" = torch.ops.aten.le.Scalar(relu_16, 0);  relu_16 = None
        where_1: "f32[128, 88, 4, 4]" = torch.ops.aten.where.self(le_1, full_default, getitem_3);  le_1 = getitem_3 = None
        add_32: "f32[88]" = torch.ops.aten.add.Tensor(primals_83, 1e-05);  primals_83 = None
        rsqrt_1: "f32[88]" = torch.ops.aten.rsqrt.default(add_32);  add_32 = None
        unsqueeze_156: "f32[1, 88]" = torch.ops.aten.unsqueeze.default(primals_82, 0);  primals_82 = None
        unsqueeze_157: "f32[1, 88, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_156, 2);  unsqueeze_156 = None
        unsqueeze_158: "f32[1, 88, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_157, 3);  unsqueeze_157 = None
        sum_3: "f32[88]" = torch.ops.aten.sum.dim_IntList(where_1, [0, 2, 3])
        sub_19: "f32[128, 88, 4, 4]" = torch.ops.aten.sub.Tensor(avg_pool2d_1, unsqueeze_158);  avg_pool2d_1 = unsqueeze_158 = None
        mul_62: "f32[128, 88, 4, 4]" = torch.ops.aten.mul.Tensor(where_1, sub_19);  sub_19 = None
        sum_4: "f32[88]" = torch.ops.aten.sum.dim_IntList(mul_62, [0, 2, 3]);  mul_62 = None
        mul_67: "f32[88]" = torch.ops.aten.mul.Tensor(rsqrt_1, primals_84);  primals_84 = None
        unsqueeze_165: "f32[1, 88]" = torch.ops.aten.unsqueeze.default(mul_67, 0);  mul_67 = None
        unsqueeze_166: "f32[1, 88, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_165, 2);  unsqueeze_165 = None
        unsqueeze_167: "f32[1, 88, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_166, 3);  unsqueeze_166 = None
        mul_68: "f32[128, 88, 4, 4]" = torch.ops.aten.mul.Tensor(where_1, unsqueeze_167);  where_1 = unsqueeze_167 = None
        mul_69: "f32[88]" = torch.ops.aten.mul.Tensor(sum_4, rsqrt_1);  sum_4 = rsqrt_1 = None
        add_38: "f32[128, 88, 4, 4]" = torch.ops.aten.add.Tensor(slice_2, mul_68);  slice_2 = mul_68 = None

        # No stacktrace found for following nodes
        avg_pool2d_backward: "f32[128, 88, 8, 8]" = torch.ops.aten.avg_pool2d_backward.default(add_38, convolution_15, [2, 2], [2, 2], [0, 0], False, True, None);  add_38 = convolution_15 = None
        convolution_backward_2 = torch.ops.aten.convolution_backward.default(avg_pool2d_backward, relu_15, primals_81, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  avg_pool2d_backward = primals_81 = None
        getitem_6: "f32[128, 176, 8, 8]" = convolution_backward_2[0]
        getitem_7: "f32[88, 176, 1, 1]" = convolution_backward_2[1];  convolution_backward_2 = None
        le_2: "b8[128, 176, 8, 8]" = torch.ops.aten.le.Scalar(relu_15, 0);  relu_15 = None
        where_2: "f32[128, 176, 8, 8]" = torch.ops.aten.where.self(le_2, full_default, getitem_6);  le_2 = getitem_6 = None
        add_30: "f32[176]" = torch.ops.aten.add.Tensor(primals_78, 1e-05);  primals_78 = None
        rsqrt_2: "f32[176]" = torch.ops.aten.rsqrt.default(add_30);  add_30 = None
        unsqueeze_168: "f32[1, 176]" = torch.ops.aten.unsqueeze.default(primals_77, 0);  primals_77 = None
        unsqueeze_169: "f32[1, 176, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_168, 2);  unsqueeze_168 = None
        unsqueeze_170: "f32[1, 176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_169, 3);  unsqueeze_169 = None
        sum_5: "f32[176]" = torch.ops.aten.sum.dim_IntList(where_2, [0, 2, 3])
        sub_20: "f32[128, 176, 8, 8]" = torch.ops.aten.sub.Tensor(cat_6, unsqueeze_170);  cat_6 = unsqueeze_170 = None
        mul_70: "f32[128, 176, 8, 8]" = torch.ops.aten.mul.Tensor(where_2, sub_20);  sub_20 = None
        sum_6: "f32[176]" = torch.ops.aten.sum.dim_IntList(mul_70, [0, 2, 3]);  mul_70 = None
        mul_75: "f32[176]" = torch.ops.aten.mul.Tensor(rsqrt_2, primals_79);  primals_79 = None
        unsqueeze_177: "f32[1, 176]" = torch.ops.aten.unsqueeze.default(mul_75, 0);  mul_75 = None
        unsqueeze_178: "f32[1, 176, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_177, 2);  unsqueeze_177 = None
        unsqueeze_179: "f32[1, 176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_178, 3);  unsqueeze_178 = None
        mul_76: "f32[128, 176, 8, 8]" = torch.ops.aten.mul.Tensor(where_2, unsqueeze_179);  where_2 = unsqueeze_179 = None
        mul_77: "f32[176]" = torch.ops.aten.mul.Tensor(sum_6, rsqrt_2);  sum_6 = rsqrt_2 = None

        # File: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/repro_model_y4.py:18 in forward, code: return torch.cat([self.branch(x), x], dim=1)
        slice_3: "f32[128, 16, 8, 8]" = torch.ops.aten.slice.Tensor(mul_76, 1, 0, 16)
        slice_4: "f32[128, 160, 8, 8]" = torch.ops.aten.slice.Tensor(mul_76, 1, 16, 176);  mul_76 = None
        convolution_backward_3 = torch.ops.aten.convolution_backward.default(slice_3, relu_14, primals_76, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]);  slice_3 = primals_76 = None
        getitem_9: "f32[128, 32, 8, 8]" = convolution_backward_3[0]
        getitem_10: "f32[16, 32, 3, 3]" = convolution_backward_3[1];  convolution_backward_3 = None
        le_3: "b8[128, 32, 8, 8]" = torch.ops.aten.le.Scalar(relu_14, 0);  relu_14 = None
        where_3: "f32[128, 32, 8, 8]" = torch.ops.aten.where.self(le_3, full_default, getitem_9);  le_3 = getitem_9 = None
        add_28: "f32[32]" = torch.ops.aten.add.Tensor(primals_73, 1e-05);  primals_73 = None
        rsqrt_3: "f32[32]" = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        unsqueeze_180: "f32[1, 32]" = torch.ops.aten.unsqueeze.default(primals_72, 0);  primals_72 = None
        unsqueeze_181: "f32[1, 32, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_180, 2);  unsqueeze_180 = None
        unsqueeze_182: "f32[1, 32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_181, 3);  unsqueeze_181 = None
        sum_7: "f32[32]" = torch.ops.aten.sum.dim_IntList(where_3, [0, 2, 3])
        sub_21: "f32[128, 32, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_182);  convolution_13 = unsqueeze_182 = None
        mul_78: "f32[128, 32, 8, 8]" = torch.ops.aten.mul.Tensor(where_3, sub_21);  sub_21 = None
        sum_8: "f32[32]" = torch.ops.aten.sum.dim_IntList(mul_78, [0, 2, 3]);  mul_78 = None
        mul_83: "f32[32]" = torch.ops.aten.mul.Tensor(rsqrt_3, primals_74);  primals_74 = None
        unsqueeze_189: "f32[1, 32]" = torch.ops.aten.unsqueeze.default(mul_83, 0);  mul_83 = None
        unsqueeze_190: "f32[1, 32, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_189, 2);  unsqueeze_189 = None
        unsqueeze_191: "f32[1, 32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_190, 3);  unsqueeze_190 = None
        mul_84: "f32[128, 32, 8, 8]" = torch.ops.aten.mul.Tensor(where_3, unsqueeze_191);  where_3 = unsqueeze_191 = None
        mul_85: "f32[32]" = torch.ops.aten.mul.Tensor(sum_8, rsqrt_3);  sum_8 = rsqrt_3 = None
        convolution_backward_4 = torch.ops.aten.convolution_backward.default(mul_84, relu_13, primals_71, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_84 = primals_71 = None
        getitem_12: "f32[128, 160, 8, 8]" = convolution_backward_4[0]
        getitem_13: "f32[32, 160, 1, 1]" = convolution_backward_4[1];  convolution_backward_4 = None
        le_4: "b8[128, 160, 8, 8]" = torch.ops.aten.le.Scalar(relu_13, 0);  relu_13 = None
        where_4: "f32[128, 160, 8, 8]" = torch.ops.aten.where.self(le_4, full_default, getitem_12);  le_4 = getitem_12 = None
        add_26: "f32[160]" = torch.ops.aten.add.Tensor(primals_68, 1e-05);  primals_68 = None
        rsqrt_4: "f32[160]" = torch.ops.aten.rsqrt.default(add_26);  add_26 = None
        unsqueeze_192: "f32[1, 160]" = torch.ops.aten.unsqueeze.default(primals_67, 0);  primals_67 = None
        unsqueeze_193: "f32[1, 160, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_192, 2);  unsqueeze_192 = None
        unsqueeze_194: "f32[1, 160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_193, 3);  unsqueeze_193 = None
        sum_9: "f32[160]" = torch.ops.aten.sum.dim_IntList(where_4, [0, 2, 3])
        sub_22: "f32[128, 160, 8, 8]" = torch.ops.aten.sub.Tensor(cat_5, unsqueeze_194);  cat_5 = unsqueeze_194 = None
        mul_86: "f32[128, 160, 8, 8]" = torch.ops.aten.mul.Tensor(where_4, sub_22);  sub_22 = None
        sum_10: "f32[160]" = torch.ops.aten.sum.dim_IntList(mul_86, [0, 2, 3]);  mul_86 = None
        mul_91: "f32[160]" = torch.ops.aten.mul.Tensor(rsqrt_4, primals_69);  primals_69 = None
        unsqueeze_201: "f32[1, 160]" = torch.ops.aten.unsqueeze.default(mul_91, 0);  mul_91 = None
        unsqueeze_202: "f32[1, 160, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_201, 2);  unsqueeze_201 = None
        unsqueeze_203: "f32[1, 160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_202, 3);  unsqueeze_202 = None
        mul_92: "f32[128, 160, 8, 8]" = torch.ops.aten.mul.Tensor(where_4, unsqueeze_203);  where_4 = unsqueeze_203 = None
        mul_93: "f32[160]" = torch.ops.aten.mul.Tensor(sum_10, rsqrt_4);  sum_10 = rsqrt_4 = None
        add_42: "f32[128, 160, 8, 8]" = torch.ops.aten.add.Tensor(slice_4, mul_92);  slice_4 = mul_92 = None
        slice_5: "f32[128, 16, 8, 8]" = torch.ops.aten.slice.Tensor(add_42, 1, 0, 16)
        slice_6: "f32[128, 144, 8, 8]" = torch.ops.aten.slice.Tensor(add_42, 1, 16, 160);  add_42 = None
        convolution_backward_5 = torch.ops.aten.convolution_backward.default(slice_5, relu_12, primals_66, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]);  slice_5 = primals_66 = None
        getitem_15: "f32[128, 32, 8, 8]" = convolution_backward_5[0]
        getitem_16: "f32[16, 32, 3, 3]" = convolution_backward_5[1];  convolution_backward_5 = None
        le_5: "b8[128, 32, 8, 8]" = torch.ops.aten.le.Scalar(relu_12, 0);  relu_12 = None
        where_5: "f32[128, 32, 8, 8]" = torch.ops.aten.where.self(le_5, full_default, getitem_15);  le_5 = getitem_15 = None
        add_24: "f32[32]" = torch.ops.aten.add.Tensor(primals_63, 1e-05);  primals_63 = None
        rsqrt_5: "f32[32]" = torch.ops.aten.rsqrt.default(add_24);  add_24 = None
        unsqueeze_204: "f32[1, 32]" = torch.ops.aten.unsqueeze.default(primals_62, 0);  primals_62 = None
        unsqueeze_205: "f32[1, 32, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_204, 2);  unsqueeze_204 = None
        unsqueeze_206: "f32[1, 32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_205, 3);  unsqueeze_205 = None
        sum_11: "f32[32]" = torch.ops.aten.sum.dim_IntList(where_5, [0, 2, 3])
        sub_23: "f32[128, 32, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_206);  convolution_11 = unsqueeze_206 = None
        mul_94: "f32[128, 32, 8, 8]" = torch.ops.aten.mul.Tensor(where_5, sub_23);  sub_23 = None
        sum_12: "f32[32]" = torch.ops.aten.sum.dim_IntList(mul_94, [0, 2, 3]);  mul_94 = None
        mul_99: "f32[32]" = torch.ops.aten.mul.Tensor(rsqrt_5, primals_64);  primals_64 = None
        unsqueeze_213: "f32[1, 32]" = torch.ops.aten.unsqueeze.default(mul_99, 0);  mul_99 = None
        unsqueeze_214: "f32[1, 32, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_213, 2);  unsqueeze_213 = None
        unsqueeze_215: "f32[1, 32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_214, 3);  unsqueeze_214 = None
        mul_100: "f32[128, 32, 8, 8]" = torch.ops.aten.mul.Tensor(where_5, unsqueeze_215);  where_5 = unsqueeze_215 = None
        mul_101: "f32[32]" = torch.ops.aten.mul.Tensor(sum_12, rsqrt_5);  sum_12 = rsqrt_5 = None
        convolution_backward_6 = torch.ops.aten.convolution_backward.default(mul_100, relu_11, primals_61, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_100 = primals_61 = None
        getitem_18: "f32[128, 144, 8, 8]" = convolution_backward_6[0]
        getitem_19: "f32[32, 144, 1, 1]" = convolution_backward_6[1];  convolution_backward_6 = None
        le_6: "b8[128, 144, 8, 8]" = torch.ops.aten.le.Scalar(relu_11, 0);  relu_11 = None
        where_6: "f32[128, 144, 8, 8]" = torch.ops.aten.where.self(le_6, full_default, getitem_18);  le_6 = getitem_18 = None
        add_22: "f32[144]" = torch.ops.aten.add.Tensor(primals_58, 1e-05);  primals_58 = None
        rsqrt_6: "f32[144]" = torch.ops.aten.rsqrt.default(add_22);  add_22 = None
        unsqueeze_216: "f32[1, 144]" = torch.ops.aten.unsqueeze.default(primals_57, 0);  primals_57 = None
        unsqueeze_217: "f32[1, 144, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_216, 2);  unsqueeze_216 = None
        unsqueeze_218: "f32[1, 144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_217, 3);  unsqueeze_217 = None
        sum_13: "f32[144]" = torch.ops.aten.sum.dim_IntList(where_6, [0, 2, 3])
        sub_24: "f32[128, 144, 8, 8]" = torch.ops.aten.sub.Tensor(cat_4, unsqueeze_218);  cat_4 = unsqueeze_218 = None
        mul_102: "f32[128, 144, 8, 8]" = torch.ops.aten.mul.Tensor(where_6, sub_24);  sub_24 = None
        sum_14: "f32[144]" = torch.ops.aten.sum.dim_IntList(mul_102, [0, 2, 3]);  mul_102 = None
        mul_107: "f32[144]" = torch.ops.aten.mul.Tensor(rsqrt_6, primals_59);  primals_59 = None
        unsqueeze_225: "f32[1, 144]" = torch.ops.aten.unsqueeze.default(mul_107, 0);  mul_107 = None
        unsqueeze_226: "f32[1, 144, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_225, 2);  unsqueeze_225 = None
        unsqueeze_227: "f32[1, 144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_226, 3);  unsqueeze_226 = None
        mul_108: "f32[128, 144, 8, 8]" = torch.ops.aten.mul.Tensor(where_6, unsqueeze_227);  where_6 = unsqueeze_227 = None
        mul_109: "f32[144]" = torch.ops.aten.mul.Tensor(sum_14, rsqrt_6);  sum_14 = rsqrt_6 = None
        add_45: "f32[128, 144, 8, 8]" = torch.ops.aten.add.Tensor(slice_6, mul_108);  slice_6 = mul_108 = None
        slice_7: "f32[128, 16, 8, 8]" = torch.ops.aten.slice.Tensor(add_45, 1, 0, 16)
        slice_8: "f32[128, 128, 8, 8]" = torch.ops.aten.slice.Tensor(add_45, 1, 16, 144);  add_45 = None
        convolution_backward_7 = torch.ops.aten.convolution_backward.default(slice_7, relu_10, primals_56, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]);  slice_7 = primals_56 = None
        getitem_21: "f32[128, 32, 8, 8]" = convolution_backward_7[0]
        getitem_22: "f32[16, 32, 3, 3]" = convolution_backward_7[1];  convolution_backward_7 = None
        le_7: "b8[128, 32, 8, 8]" = torch.ops.aten.le.Scalar(relu_10, 0);  relu_10 = None
        where_7: "f32[128, 32, 8, 8]" = torch.ops.aten.where.self(le_7, full_default, getitem_21);  le_7 = getitem_21 = None
        add_20: "f32[32]" = torch.ops.aten.add.Tensor(primals_53, 1e-05);  primals_53 = None
        rsqrt_7: "f32[32]" = torch.ops.aten.rsqrt.default(add_20);  add_20 = None
        unsqueeze_228: "f32[1, 32]" = torch.ops.aten.unsqueeze.default(primals_52, 0);  primals_52 = None
        unsqueeze_229: "f32[1, 32, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_228, 2);  unsqueeze_228 = None
        unsqueeze_230: "f32[1, 32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_229, 3);  unsqueeze_229 = None
        sum_15: "f32[32]" = torch.ops.aten.sum.dim_IntList(where_7, [0, 2, 3])
        sub_25: "f32[128, 32, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_230);  convolution_9 = unsqueeze_230 = None
        mul_110: "f32[128, 32, 8, 8]" = torch.ops.aten.mul.Tensor(where_7, sub_25);  sub_25 = None
        sum_16: "f32[32]" = torch.ops.aten.sum.dim_IntList(mul_110, [0, 2, 3]);  mul_110 = None
        mul_115: "f32[32]" = torch.ops.aten.mul.Tensor(rsqrt_7, primals_54);  primals_54 = None
        unsqueeze_237: "f32[1, 32]" = torch.ops.aten.unsqueeze.default(mul_115, 0);  mul_115 = None
        unsqueeze_238: "f32[1, 32, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_237, 2);  unsqueeze_237 = None
        unsqueeze_239: "f32[1, 32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_238, 3);  unsqueeze_238 = None
        mul_116: "f32[128, 32, 8, 8]" = torch.ops.aten.mul.Tensor(where_7, unsqueeze_239);  where_7 = unsqueeze_239 = None
        mul_117: "f32[32]" = torch.ops.aten.mul.Tensor(sum_16, rsqrt_7);  sum_16 = rsqrt_7 = None
        convolution_backward_8 = torch.ops.aten.convolution_backward.default(mul_116, relu_9, primals_51, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_116 = primals_51 = None
        getitem_24: "f32[128, 128, 8, 8]" = convolution_backward_8[0]
        getitem_25: "f32[32, 128, 1, 1]" = convolution_backward_8[1];  convolution_backward_8 = None
        le_8: "b8[128, 128, 8, 8]" = torch.ops.aten.le.Scalar(relu_9, 0);  relu_9 = None
        where_8: "f32[128, 128, 8, 8]" = torch.ops.aten.where.self(le_8, full_default, getitem_24);  le_8 = getitem_24 = None
        add_18: "f32[128]" = torch.ops.aten.add.Tensor(primals_48, 1e-05);  primals_48 = None
        rsqrt_8: "f32[128]" = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
        unsqueeze_240: "f32[1, 128]" = torch.ops.aten.unsqueeze.default(primals_47, 0);  primals_47 = None
        unsqueeze_241: "f32[1, 128, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_240, 2);  unsqueeze_240 = None
        unsqueeze_242: "f32[1, 128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_241, 3);  unsqueeze_241 = None
        sum_17: "f32[128]" = torch.ops.aten.sum.dim_IntList(where_8, [0, 2, 3])
        sub_26: "f32[128, 128, 8, 8]" = torch.ops.aten.sub.Tensor(cat_3, unsqueeze_242);  cat_3 = unsqueeze_242 = None
        mul_118: "f32[128, 128, 8, 8]" = torch.ops.aten.mul.Tensor(where_8, sub_26);  sub_26 = None
        sum_18: "f32[128]" = torch.ops.aten.sum.dim_IntList(mul_118, [0, 2, 3]);  mul_118 = None
        mul_123: "f32[128]" = torch.ops.aten.mul.Tensor(rsqrt_8, primals_49);  primals_49 = None
        unsqueeze_249: "f32[1, 128]" = torch.ops.aten.unsqueeze.default(mul_123, 0);  mul_123 = None
        unsqueeze_250: "f32[1, 128, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_249, 2);  unsqueeze_249 = None
        unsqueeze_251: "f32[1, 128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_250, 3);  unsqueeze_250 = None
        mul_124: "f32[128, 128, 8, 8]" = torch.ops.aten.mul.Tensor(where_8, unsqueeze_251);  where_8 = unsqueeze_251 = None
        mul_125: "f32[128]" = torch.ops.aten.mul.Tensor(sum_18, rsqrt_8);  sum_18 = rsqrt_8 = None
        add_48: "f32[128, 128, 8, 8]" = torch.ops.aten.add.Tensor(slice_8, mul_124);  slice_8 = mul_124 = None
        slice_9: "f32[128, 16, 8, 8]" = torch.ops.aten.slice.Tensor(add_48, 1, 0, 16)
        slice_10: "f32[128, 112, 8, 8]" = torch.ops.aten.slice.Tensor(add_48, 1, 16, 128);  add_48 = None
        convolution_backward_9 = torch.ops.aten.convolution_backward.default(slice_9, relu_8, primals_46, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]);  slice_9 = primals_46 = None
        getitem_27: "f32[128, 32, 8, 8]" = convolution_backward_9[0]
        getitem_28: "f32[16, 32, 3, 3]" = convolution_backward_9[1];  convolution_backward_9 = None
        le_9: "b8[128, 32, 8, 8]" = torch.ops.aten.le.Scalar(relu_8, 0);  relu_8 = None
        where_9: "f32[128, 32, 8, 8]" = torch.ops.aten.where.self(le_9, full_default, getitem_27);  le_9 = getitem_27 = None
        add_16: "f32[32]" = torch.ops.aten.add.Tensor(primals_43, 1e-05);  primals_43 = None
        rsqrt_9: "f32[32]" = torch.ops.aten.rsqrt.default(add_16);  add_16 = None
        unsqueeze_252: "f32[1, 32]" = torch.ops.aten.unsqueeze.default(primals_42, 0);  primals_42 = None
        unsqueeze_253: "f32[1, 32, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_252, 2);  unsqueeze_252 = None
        unsqueeze_254: "f32[1, 32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_253, 3);  unsqueeze_253 = None
        sum_19: "f32[32]" = torch.ops.aten.sum.dim_IntList(where_9, [0, 2, 3])
        sub_27: "f32[128, 32, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_254);  convolution_7 = unsqueeze_254 = None
        mul_126: "f32[128, 32, 8, 8]" = torch.ops.aten.mul.Tensor(where_9, sub_27);  sub_27 = None
        sum_20: "f32[32]" = torch.ops.aten.sum.dim_IntList(mul_126, [0, 2, 3]);  mul_126 = None
        mul_131: "f32[32]" = torch.ops.aten.mul.Tensor(rsqrt_9, primals_44);  primals_44 = None
        unsqueeze_261: "f32[1, 32]" = torch.ops.aten.unsqueeze.default(mul_131, 0);  mul_131 = None
        unsqueeze_262: "f32[1, 32, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_261, 2);  unsqueeze_261 = None
        unsqueeze_263: "f32[1, 32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_262, 3);  unsqueeze_262 = None
        mul_132: "f32[128, 32, 8, 8]" = torch.ops.aten.mul.Tensor(where_9, unsqueeze_263);  where_9 = unsqueeze_263 = None
        mul_133: "f32[32]" = torch.ops.aten.mul.Tensor(sum_20, rsqrt_9);  sum_20 = rsqrt_9 = None
        convolution_backward_10 = torch.ops.aten.convolution_backward.default(mul_132, relu_7, primals_41, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_132 = primals_41 = None
        getitem_30: "f32[128, 112, 8, 8]" = convolution_backward_10[0]
        getitem_31: "f32[32, 112, 1, 1]" = convolution_backward_10[1];  convolution_backward_10 = None
        le_10: "b8[128, 112, 8, 8]" = torch.ops.aten.le.Scalar(relu_7, 0);  relu_7 = None
        where_10: "f32[128, 112, 8, 8]" = torch.ops.aten.where.self(le_10, full_default, getitem_30);  le_10 = getitem_30 = None
        add_14: "f32[112]" = torch.ops.aten.add.Tensor(primals_38, 1e-05);  primals_38 = None
        rsqrt_10: "f32[112]" = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
        unsqueeze_264: "f32[1, 112]" = torch.ops.aten.unsqueeze.default(primals_37, 0);  primals_37 = None
        unsqueeze_265: "f32[1, 112, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_264, 2);  unsqueeze_264 = None
        unsqueeze_266: "f32[1, 112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_265, 3);  unsqueeze_265 = None
        sum_21: "f32[112]" = torch.ops.aten.sum.dim_IntList(where_10, [0, 2, 3])
        sub_28: "f32[128, 112, 8, 8]" = torch.ops.aten.sub.Tensor(cat_2, unsqueeze_266);  cat_2 = unsqueeze_266 = None
        mul_134: "f32[128, 112, 8, 8]" = torch.ops.aten.mul.Tensor(where_10, sub_28);  sub_28 = None
        sum_22: "f32[112]" = torch.ops.aten.sum.dim_IntList(mul_134, [0, 2, 3]);  mul_134 = None
        mul_139: "f32[112]" = torch.ops.aten.mul.Tensor(rsqrt_10, primals_39);  primals_39 = None
        unsqueeze_273: "f32[1, 112]" = torch.ops.aten.unsqueeze.default(mul_139, 0);  mul_139 = None
        unsqueeze_274: "f32[1, 112, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_273, 2);  unsqueeze_273 = None
        unsqueeze_275: "f32[1, 112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_274, 3);  unsqueeze_274 = None
        mul_140: "f32[128, 112, 8, 8]" = torch.ops.aten.mul.Tensor(where_10, unsqueeze_275);  where_10 = unsqueeze_275 = None
        mul_141: "f32[112]" = torch.ops.aten.mul.Tensor(sum_22, rsqrt_10);  sum_22 = rsqrt_10 = None
        add_51: "f32[128, 112, 8, 8]" = torch.ops.aten.add.Tensor(slice_10, mul_140);  slice_10 = mul_140 = None
        slice_11: "f32[128, 16, 8, 8]" = torch.ops.aten.slice.Tensor(add_51, 1, 0, 16)
        slice_12: "f32[128, 96, 8, 8]" = torch.ops.aten.slice.Tensor(add_51, 1, 16, 112);  add_51 = None
        convolution_backward_11 = torch.ops.aten.convolution_backward.default(slice_11, relu_6, primals_36, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]);  slice_11 = primals_36 = None
        getitem_33: "f32[128, 32, 8, 8]" = convolution_backward_11[0]
        getitem_34: "f32[16, 32, 3, 3]" = convolution_backward_11[1];  convolution_backward_11 = None
        le_11: "b8[128, 32, 8, 8]" = torch.ops.aten.le.Scalar(relu_6, 0);  relu_6 = None
        where_11: "f32[128, 32, 8, 8]" = torch.ops.aten.where.self(le_11, full_default, getitem_33);  le_11 = getitem_33 = None
        add_12: "f32[32]" = torch.ops.aten.add.Tensor(primals_33, 1e-05);  primals_33 = None
        rsqrt_11: "f32[32]" = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
        unsqueeze_276: "f32[1, 32]" = torch.ops.aten.unsqueeze.default(primals_32, 0);  primals_32 = None
        unsqueeze_277: "f32[1, 32, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_276, 2);  unsqueeze_276 = None
        unsqueeze_278: "f32[1, 32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_277, 3);  unsqueeze_277 = None
        sum_23: "f32[32]" = torch.ops.aten.sum.dim_IntList(where_11, [0, 2, 3])
        sub_29: "f32[128, 32, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_278);  convolution_5 = unsqueeze_278 = None
        mul_142: "f32[128, 32, 8, 8]" = torch.ops.aten.mul.Tensor(where_11, sub_29);  sub_29 = None
        sum_24: "f32[32]" = torch.ops.aten.sum.dim_IntList(mul_142, [0, 2, 3]);  mul_142 = None
        mul_147: "f32[32]" = torch.ops.aten.mul.Tensor(rsqrt_11, primals_34);  primals_34 = None
        unsqueeze_285: "f32[1, 32]" = torch.ops.aten.unsqueeze.default(mul_147, 0);  mul_147 = None
        unsqueeze_286: "f32[1, 32, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_285, 2);  unsqueeze_285 = None
        unsqueeze_287: "f32[1, 32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_286, 3);  unsqueeze_286 = None
        mul_148: "f32[128, 32, 8, 8]" = torch.ops.aten.mul.Tensor(where_11, unsqueeze_287);  where_11 = unsqueeze_287 = None
        mul_149: "f32[32]" = torch.ops.aten.mul.Tensor(sum_24, rsqrt_11);  sum_24 = rsqrt_11 = None
        convolution_backward_12 = torch.ops.aten.convolution_backward.default(mul_148, relu_5, primals_31, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_148 = primals_31 = None
        getitem_36: "f32[128, 96, 8, 8]" = convolution_backward_12[0]
        getitem_37: "f32[32, 96, 1, 1]" = convolution_backward_12[1];  convolution_backward_12 = None
        le_12: "b8[128, 96, 8, 8]" = torch.ops.aten.le.Scalar(relu_5, 0);  relu_5 = None
        where_12: "f32[128, 96, 8, 8]" = torch.ops.aten.where.self(le_12, full_default, getitem_36);  le_12 = getitem_36 = None
        add_10: "f32[96]" = torch.ops.aten.add.Tensor(primals_28, 1e-05);  primals_28 = None
        rsqrt_12: "f32[96]" = torch.ops.aten.rsqrt.default(add_10);  add_10 = None
        unsqueeze_288: "f32[1, 96]" = torch.ops.aten.unsqueeze.default(primals_27, 0);  primals_27 = None
        unsqueeze_289: "f32[1, 96, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_288, 2);  unsqueeze_288 = None
        unsqueeze_290: "f32[1, 96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_289, 3);  unsqueeze_289 = None
        sum_25: "f32[96]" = torch.ops.aten.sum.dim_IntList(where_12, [0, 2, 3])
        sub_30: "f32[128, 96, 8, 8]" = torch.ops.aten.sub.Tensor(cat_1, unsqueeze_290);  cat_1 = unsqueeze_290 = None
        mul_150: "f32[128, 96, 8, 8]" = torch.ops.aten.mul.Tensor(where_12, sub_30);  sub_30 = None
        sum_26: "f32[96]" = torch.ops.aten.sum.dim_IntList(mul_150, [0, 2, 3]);  mul_150 = None
        mul_155: "f32[96]" = torch.ops.aten.mul.Tensor(rsqrt_12, primals_29);  primals_29 = None
        unsqueeze_297: "f32[1, 96]" = torch.ops.aten.unsqueeze.default(mul_155, 0);  mul_155 = None
        unsqueeze_298: "f32[1, 96, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_297, 2);  unsqueeze_297 = None
        unsqueeze_299: "f32[1, 96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_298, 3);  unsqueeze_298 = None
        mul_156: "f32[128, 96, 8, 8]" = torch.ops.aten.mul.Tensor(where_12, unsqueeze_299);  where_12 = unsqueeze_299 = None
        mul_157: "f32[96]" = torch.ops.aten.mul.Tensor(sum_26, rsqrt_12);  sum_26 = rsqrt_12 = None
        add_54: "f32[128, 96, 8, 8]" = torch.ops.aten.add.Tensor(slice_12, mul_156);  slice_12 = mul_156 = None
        slice_13: "f32[128, 16, 8, 8]" = torch.ops.aten.slice.Tensor(add_54, 1, 0, 16)
        slice_14: "f32[128, 80, 8, 8]" = torch.ops.aten.slice.Tensor(add_54, 1, 16, 96);  add_54 = None
        convolution_backward_13 = torch.ops.aten.convolution_backward.default(slice_13, relu_4, primals_26, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]);  slice_13 = primals_26 = None
        getitem_39: "f32[128, 32, 8, 8]" = convolution_backward_13[0]
        getitem_40: "f32[16, 32, 3, 3]" = convolution_backward_13[1];  convolution_backward_13 = None
        le_13: "b8[128, 32, 8, 8]" = torch.ops.aten.le.Scalar(relu_4, 0);  relu_4 = None
        where_13: "f32[128, 32, 8, 8]" = torch.ops.aten.where.self(le_13, full_default, getitem_39);  le_13 = getitem_39 = None
        add_8: "f32[32]" = torch.ops.aten.add.Tensor(primals_23, 1e-05);  primals_23 = None
        rsqrt_13: "f32[32]" = torch.ops.aten.rsqrt.default(add_8);  add_8 = None
        unsqueeze_300: "f32[1, 32]" = torch.ops.aten.unsqueeze.default(primals_22, 0);  primals_22 = None
        unsqueeze_301: "f32[1, 32, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_300, 2);  unsqueeze_300 = None
        unsqueeze_302: "f32[1, 32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_301, 3);  unsqueeze_301 = None
        sum_27: "f32[32]" = torch.ops.aten.sum.dim_IntList(where_13, [0, 2, 3])
        sub_31: "f32[128, 32, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_302);  convolution_3 = unsqueeze_302 = None
        mul_158: "f32[128, 32, 8, 8]" = torch.ops.aten.mul.Tensor(where_13, sub_31);  sub_31 = None
        sum_28: "f32[32]" = torch.ops.aten.sum.dim_IntList(mul_158, [0, 2, 3]);  mul_158 = None
        mul_163: "f32[32]" = torch.ops.aten.mul.Tensor(rsqrt_13, primals_24);  primals_24 = None
        unsqueeze_309: "f32[1, 32]" = torch.ops.aten.unsqueeze.default(mul_163, 0);  mul_163 = None
        unsqueeze_310: "f32[1, 32, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_309, 2);  unsqueeze_309 = None
        unsqueeze_311: "f32[1, 32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_310, 3);  unsqueeze_310 = None
        mul_164: "f32[128, 32, 8, 8]" = torch.ops.aten.mul.Tensor(where_13, unsqueeze_311);  where_13 = unsqueeze_311 = None
        mul_165: "f32[32]" = torch.ops.aten.mul.Tensor(sum_28, rsqrt_13);  sum_28 = rsqrt_13 = None
        convolution_backward_14 = torch.ops.aten.convolution_backward.default(mul_164, relu_3, primals_21, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_164 = primals_21 = None
        getitem_42: "f32[128, 80, 8, 8]" = convolution_backward_14[0]
        getitem_43: "f32[32, 80, 1, 1]" = convolution_backward_14[1];  convolution_backward_14 = None
        le_14: "b8[128, 80, 8, 8]" = torch.ops.aten.le.Scalar(relu_3, 0);  relu_3 = None
        where_14: "f32[128, 80, 8, 8]" = torch.ops.aten.where.self(le_14, full_default, getitem_42);  le_14 = getitem_42 = None
        add_6: "f32[80]" = torch.ops.aten.add.Tensor(primals_18, 1e-05);  primals_18 = None
        rsqrt_14: "f32[80]" = torch.ops.aten.rsqrt.default(add_6);  add_6 = None
        unsqueeze_312: "f32[1, 80]" = torch.ops.aten.unsqueeze.default(primals_17, 0);  primals_17 = None
        unsqueeze_313: "f32[1, 80, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_312, 2);  unsqueeze_312 = None
        unsqueeze_314: "f32[1, 80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_313, 3);  unsqueeze_313 = None
        sum_29: "f32[80]" = torch.ops.aten.sum.dim_IntList(where_14, [0, 2, 3])
        sub_32: "f32[128, 80, 8, 8]" = torch.ops.aten.sub.Tensor(avg_pool2d, unsqueeze_314);  avg_pool2d = unsqueeze_314 = None
        mul_166: "f32[128, 80, 8, 8]" = torch.ops.aten.mul.Tensor(where_14, sub_32);  sub_32 = None
        sum_30: "f32[80]" = torch.ops.aten.sum.dim_IntList(mul_166, [0, 2, 3]);  mul_166 = None
        mul_171: "f32[80]" = torch.ops.aten.mul.Tensor(rsqrt_14, primals_19);  primals_19 = None
        unsqueeze_321: "f32[1, 80]" = torch.ops.aten.unsqueeze.default(mul_171, 0);  mul_171 = None
        unsqueeze_322: "f32[1, 80, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_321, 2);  unsqueeze_321 = None
        unsqueeze_323: "f32[1, 80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_322, 3);  unsqueeze_322 = None
        mul_172: "f32[128, 80, 8, 8]" = torch.ops.aten.mul.Tensor(where_14, unsqueeze_323);  where_14 = unsqueeze_323 = None
        mul_173: "f32[80]" = torch.ops.aten.mul.Tensor(sum_30, rsqrt_14);  sum_30 = rsqrt_14 = None
        add_57: "f32[128, 80, 8, 8]" = torch.ops.aten.add.Tensor(slice_14, mul_172);  slice_14 = mul_172 = None

        # No stacktrace found for following nodes
        avg_pool2d_backward_1: "f32[128, 80, 16, 16]" = torch.ops.aten.avg_pool2d_backward.default(add_57, convolution_2, [2, 2], [2, 2], [0, 0], False, True, None);  add_57 = convolution_2 = None
        convolution_backward_15 = torch.ops.aten.convolution_backward.default(avg_pool2d_backward_1, relu_2, primals_16, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  avg_pool2d_backward_1 = primals_16 = None
        getitem_45: "f32[128, 160, 16, 16]" = convolution_backward_15[0]
        getitem_46: "f32[80, 160, 1, 1]" = convolution_backward_15[1];  convolution_backward_15 = None
        le_15: "b8[128, 160, 16, 16]" = torch.ops.aten.le.Scalar(relu_2, 0);  relu_2 = None
        where_15: "f32[128, 160, 16, 16]" = torch.ops.aten.where.self(le_15, full_default, getitem_45);  le_15 = getitem_45 = None
        add_4: "f32[160]" = torch.ops.aten.add.Tensor(primals_13, 1e-05);  primals_13 = None
        rsqrt_15: "f32[160]" = torch.ops.aten.rsqrt.default(add_4);  add_4 = None
        unsqueeze_324: "f32[1, 160]" = torch.ops.aten.unsqueeze.default(primals_12, 0);  primals_12 = None
        unsqueeze_325: "f32[1, 160, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_324, 2);  unsqueeze_324 = None
        unsqueeze_326: "f32[1, 160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_325, 3);  unsqueeze_325 = None
        sum_31: "f32[160]" = torch.ops.aten.sum.dim_IntList(where_15, [0, 2, 3])
        sub_33: "f32[128, 160, 16, 16]" = torch.ops.aten.sub.Tensor(cat, unsqueeze_326);  cat = unsqueeze_326 = None
        mul_174: "f32[128, 160, 16, 16]" = torch.ops.aten.mul.Tensor(where_15, sub_33);  sub_33 = None
        sum_32: "f32[160]" = torch.ops.aten.sum.dim_IntList(mul_174, [0, 2, 3]);  mul_174 = None
        mul_179: "f32[160]" = torch.ops.aten.mul.Tensor(rsqrt_15, primals_14);  primals_14 = None
        unsqueeze_333: "f32[1, 160]" = torch.ops.aten.unsqueeze.default(mul_179, 0);  mul_179 = None
        unsqueeze_334: "f32[1, 160, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_333, 2);  unsqueeze_333 = None
        unsqueeze_335: "f32[1, 160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_334, 3);  unsqueeze_334 = None
        mul_180: "f32[128, 160, 16, 16]" = torch.ops.aten.mul.Tensor(where_15, unsqueeze_335);  where_15 = unsqueeze_335 = None
        mul_181: "f32[160]" = torch.ops.aten.mul.Tensor(sum_32, rsqrt_15);  sum_32 = rsqrt_15 = None

        # File: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/repro_model_y4.py:18 in forward, code: return torch.cat([self.branch(x), x], dim=1)
        slice_15: "f32[128, 16, 16, 16]" = torch.ops.aten.slice.Tensor(mul_180, 1, 0, 16)
        slice_16: "f32[128, 144, 16, 16]" = torch.ops.aten.slice.Tensor(mul_180, 1, 16, 160);  mul_180 = None
        convolution_backward_16 = torch.ops.aten.convolution_backward.default(slice_15, relu_1, primals_11, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]);  slice_15 = primals_11 = None
        getitem_48: "f32[128, 32, 16, 16]" = convolution_backward_16[0]
        getitem_49: "f32[16, 32, 3, 3]" = convolution_backward_16[1];  convolution_backward_16 = None
        le_16: "b8[128, 32, 16, 16]" = torch.ops.aten.le.Scalar(relu_1, 0);  relu_1 = None
        where_16: "f32[128, 32, 16, 16]" = torch.ops.aten.where.self(le_16, full_default, getitem_48);  le_16 = getitem_48 = None
        add_2: "f32[32]" = torch.ops.aten.add.Tensor(primals_8, 1e-05);  primals_8 = None
        rsqrt_16: "f32[32]" = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        unsqueeze_336: "f32[1, 32]" = torch.ops.aten.unsqueeze.default(primals_7, 0);  primals_7 = None
        unsqueeze_337: "f32[1, 32, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_336, 2);  unsqueeze_336 = None
        unsqueeze_338: "f32[1, 32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_337, 3);  unsqueeze_337 = None
        sum_33: "f32[32]" = torch.ops.aten.sum.dim_IntList(where_16, [0, 2, 3])
        sub_34: "f32[128, 32, 16, 16]" = torch.ops.aten.sub.Tensor(convolution, unsqueeze_338);  convolution = unsqueeze_338 = None
        mul_182: "f32[128, 32, 16, 16]" = torch.ops.aten.mul.Tensor(where_16, sub_34);  sub_34 = None
        sum_34: "f32[32]" = torch.ops.aten.sum.dim_IntList(mul_182, [0, 2, 3]);  mul_182 = None
        mul_187: "f32[32]" = torch.ops.aten.mul.Tensor(rsqrt_16, primals_9);  primals_9 = None
        unsqueeze_345: "f32[1, 32]" = torch.ops.aten.unsqueeze.default(mul_187, 0);  mul_187 = None
        unsqueeze_346: "f32[1, 32, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_345, 2);  unsqueeze_345 = None
        unsqueeze_347: "f32[1, 32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_346, 3);  unsqueeze_346 = None
        mul_188: "f32[128, 32, 16, 16]" = torch.ops.aten.mul.Tensor(where_16, unsqueeze_347);  where_16 = unsqueeze_347 = None
        mul_189: "f32[32]" = torch.ops.aten.mul.Tensor(sum_34, rsqrt_16);  sum_34 = rsqrt_16 = None
        convolution_backward_17 = torch.ops.aten.convolution_backward.default(mul_188, relu, primals_6, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_188 = primals_6 = None
        getitem_51: "f32[128, 144, 16, 16]" = convolution_backward_17[0]
        getitem_52: "f32[32, 144, 1, 1]" = convolution_backward_17[1];  convolution_backward_17 = None
        le_17: "b8[128, 144, 16, 16]" = torch.ops.aten.le.Scalar(relu, 0);  relu = None
        where_17: "f32[128, 144, 16, 16]" = torch.ops.aten.where.self(le_17, full_default, getitem_51);  le_17 = full_default = getitem_51 = None
        add: "f32[144]" = torch.ops.aten.add.Tensor(primals_3, 1e-05);  primals_3 = None
        rsqrt_17: "f32[144]" = torch.ops.aten.rsqrt.default(add);  add = None
        unsqueeze_348: "f32[1, 144]" = torch.ops.aten.unsqueeze.default(primals_2, 0);  primals_2 = None
        unsqueeze_349: "f32[1, 144, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_348, 2);  unsqueeze_348 = None
        unsqueeze_350: "f32[1, 144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_349, 3);  unsqueeze_349 = None
        sum_35: "f32[144]" = torch.ops.aten.sum.dim_IntList(where_17, [0, 2, 3])
        sub_35: "f32[128, 144, 16, 16]" = torch.ops.aten.sub.Tensor(primals_1, unsqueeze_350);  primals_1 = unsqueeze_350 = None
        mul_190: "f32[128, 144, 16, 16]" = torch.ops.aten.mul.Tensor(where_17, sub_35);  sub_35 = None
        sum_36: "f32[144]" = torch.ops.aten.sum.dim_IntList(mul_190, [0, 2, 3]);  mul_190 = None
        mul_195: "f32[144]" = torch.ops.aten.mul.Tensor(rsqrt_17, primals_4);  primals_4 = None
        unsqueeze_357: "f32[1, 144]" = torch.ops.aten.unsqueeze.default(mul_195, 0);  mul_195 = None
        unsqueeze_358: "f32[1, 144, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_357, 2);  unsqueeze_357 = None
        unsqueeze_359: "f32[1, 144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_358, 3);  unsqueeze_358 = None
        mul_196: "f32[128, 144, 16, 16]" = torch.ops.aten.mul.Tensor(where_17, unsqueeze_359);  where_17 = unsqueeze_359 = None
        mul_197: "f32[144]" = torch.ops.aten.mul.Tensor(sum_36, rsqrt_17);  sum_36 = rsqrt_17 = None
        add_61: "f32[128, 144, 16, 16]" = torch.ops.aten.add.Tensor(slice_16, mul_196);  slice_16 = mul_196 = None
        return (add_61, None, None, mul_197, sum_35, getitem_52, None, None, mul_189, sum_33, getitem_49, None, None, mul_181, sum_31, getitem_46, None, None, mul_173, sum_29, getitem_43, None, None, mul_165, sum_27, getitem_40, None, None, mul_157, sum_25, getitem_37, None, None, mul_149, sum_23, getitem_34, None, None, mul_141, sum_21, getitem_31, None, None, mul_133, sum_19, getitem_28, None, None, mul_125, sum_17, getitem_25, None, None, mul_117, sum_15, getitem_22, None, None, mul_109, sum_13, getitem_19, None, None, mul_101, sum_11, getitem_16, None, None, mul_93, sum_9, getitem_13, None, None, mul_85, sum_7, getitem_10, None, None, mul_77, sum_5, getitem_7, None, None, mul_69, sum_3, getitem_4, None, None, mul_61, sum_1, getitem_1)
