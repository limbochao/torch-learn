class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[128, 144, 16, 16]", primals_2: "f32[144]", primals_3: "f32[144]", primals_4: "f32[144]", primals_5: "f32[144]", primals_6: "f32[32, 144, 1, 1]", primals_7: "f32[32]", primals_8: "f32[32]", primals_9: "f32[32]", primals_10: "f32[32]", primals_11: "f32[16, 32, 3, 3]", primals_12: "f32[160]", primals_13: "f32[160]", primals_14: "f32[160]", primals_15: "f32[160]", primals_16: "f32[80, 160, 1, 1]", primals_17: "f32[80]", primals_18: "f32[80]", primals_19: "f32[80]", primals_20: "f32[80]", primals_21: "f32[32, 80, 1, 1]", primals_22: "f32[32]", primals_23: "f32[32]", primals_24: "f32[32]", primals_25: "f32[32]", primals_26: "f32[16, 32, 3, 3]", primals_27: "f32[96]", primals_28: "f32[96]", primals_29: "f32[96]", primals_30: "f32[96]", primals_31: "f32[32, 96, 1, 1]", primals_32: "f32[32]", primals_33: "f32[32]", primals_34: "f32[32]", primals_35: "f32[32]", primals_36: "f32[16, 32, 3, 3]", primals_37: "f32[112]", primals_38: "f32[112]", primals_39: "f32[112]", primals_40: "f32[112]", primals_41: "f32[32, 112, 1, 1]", primals_42: "f32[32]", primals_43: "f32[32]", primals_44: "f32[32]", primals_45: "f32[32]", primals_46: "f32[16, 32, 3, 3]", primals_47: "f32[128]", primals_48: "f32[128]", primals_49: "f32[128]", primals_50: "f32[128]", primals_51: "f32[32, 128, 1, 1]", primals_52: "f32[32]", primals_53: "f32[32]", primals_54: "f32[32]", primals_55: "f32[32]", primals_56: "f32[16, 32, 3, 3]", primals_57: "f32[144]", primals_58: "f32[144]", primals_59: "f32[144]", primals_60: "f32[144]", primals_61: "f32[32, 144, 1, 1]", primals_62: "f32[32]", primals_63: "f32[32]", primals_64: "f32[32]", primals_65: "f32[32]", primals_66: "f32[16, 32, 3, 3]", primals_67: "f32[160]", primals_68: "f32[160]", primals_69: "f32[160]", primals_70: "f32[160]", primals_71: "f32[32, 160, 1, 1]", primals_72: "f32[32]", primals_73: "f32[32]", primals_74: "f32[32]", primals_75: "f32[32]", primals_76: "f32[16, 32, 3, 3]", primals_77: "f32[176]", primals_78: "f32[176]", primals_79: "f32[176]", primals_80: "f32[176]", primals_81: "f32[88, 176, 1, 1]", primals_82: "f32[88]", primals_83: "f32[88]", primals_84: "f32[88]", primals_85: "f32[88]", primals_86: "f32[32, 88, 1, 1]", primals_87: "f32[32]", primals_88: "f32[32]", primals_89: "f32[32]", primals_90: "f32[32]", primals_91: "f32[16, 32, 3, 3]"):
        # File: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/repro_model_y4.py:18 in forward, code: return torch.cat([self.branch(x), x], dim=1)
        add: "f32[144]" = torch.ops.aten.add.Tensor(primals_3, 1e-05)
        sqrt: "f32[144]" = torch.ops.aten.sqrt.default(add);  add = None
        reciprocal: "f32[144]" = torch.ops.aten.reciprocal.default(sqrt);  sqrt = None
        mul: "f32[144]" = torch.ops.aten.mul.Tensor(reciprocal, 1);  reciprocal = None
        unsqueeze: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(primals_2, -1)
        unsqueeze_1: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, -1);  unsqueeze = None
        unsqueeze_2: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(mul, -1);  mul = None
        unsqueeze_3: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_2, -1);  unsqueeze_2 = None
        sub: "f32[128, 144, 16, 16]" = torch.ops.aten.sub.Tensor(primals_1, unsqueeze_1);  unsqueeze_1 = None
        mul_1: "f32[128, 144, 16, 16]" = torch.ops.aten.mul.Tensor(sub, unsqueeze_3);  sub = unsqueeze_3 = None
        unsqueeze_4: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(primals_4, -1)
        unsqueeze_5: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_4, -1);  unsqueeze_4 = None
        mul_2: "f32[128, 144, 16, 16]" = torch.ops.aten.mul.Tensor(mul_1, unsqueeze_5);  mul_1 = unsqueeze_5 = None
        unsqueeze_6: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(primals_5, -1);  primals_5 = None
        unsqueeze_7: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_6, -1);  unsqueeze_6 = None
        add_1: "f32[128, 144, 16, 16]" = torch.ops.aten.add.Tensor(mul_2, unsqueeze_7);  mul_2 = unsqueeze_7 = None
        relu: "f32[128, 144, 16, 16]" = torch.ops.aten.relu.default(add_1);  add_1 = None
        convolution: "f32[128, 32, 16, 16]" = torch.ops.aten.convolution.default(relu, primals_6, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_2: "f32[32]" = torch.ops.aten.add.Tensor(primals_8, 1e-05)
        sqrt_1: "f32[32]" = torch.ops.aten.sqrt.default(add_2);  add_2 = None
        reciprocal_1: "f32[32]" = torch.ops.aten.reciprocal.default(sqrt_1);  sqrt_1 = None
        mul_3: "f32[32]" = torch.ops.aten.mul.Tensor(reciprocal_1, 1);  reciprocal_1 = None
        unsqueeze_8: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(primals_7, -1)
        unsqueeze_9: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_8, -1);  unsqueeze_8 = None
        unsqueeze_10: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(mul_3, -1);  mul_3 = None
        unsqueeze_11: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_10, -1);  unsqueeze_10 = None
        sub_1: "f32[128, 32, 16, 16]" = torch.ops.aten.sub.Tensor(convolution, unsqueeze_9);  unsqueeze_9 = None
        mul_4: "f32[128, 32, 16, 16]" = torch.ops.aten.mul.Tensor(sub_1, unsqueeze_11);  sub_1 = unsqueeze_11 = None
        unsqueeze_12: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(primals_9, -1)
        unsqueeze_13: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_12, -1);  unsqueeze_12 = None
        mul_5: "f32[128, 32, 16, 16]" = torch.ops.aten.mul.Tensor(mul_4, unsqueeze_13);  mul_4 = unsqueeze_13 = None
        unsqueeze_14: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(primals_10, -1);  primals_10 = None
        unsqueeze_15: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_14, -1);  unsqueeze_14 = None
        add_3: "f32[128, 32, 16, 16]" = torch.ops.aten.add.Tensor(mul_5, unsqueeze_15);  mul_5 = unsqueeze_15 = None
        relu_1: "f32[128, 32, 16, 16]" = torch.ops.aten.relu.default(add_3);  add_3 = None
        convolution_1: "f32[128, 16, 16, 16]" = torch.ops.aten.convolution.default(relu_1, primals_11, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1)
        cat: "f32[128, 160, 16, 16]" = torch.ops.aten.cat.default([convolution_1, primals_1], 1);  convolution_1 = None

        # No stacktrace found for following nodes
        add_4: "f32[160]" = torch.ops.aten.add.Tensor(primals_13, 1e-05)
        sqrt_2: "f32[160]" = torch.ops.aten.sqrt.default(add_4);  add_4 = None
        reciprocal_2: "f32[160]" = torch.ops.aten.reciprocal.default(sqrt_2);  sqrt_2 = None
        mul_6: "f32[160]" = torch.ops.aten.mul.Tensor(reciprocal_2, 1);  reciprocal_2 = None
        unsqueeze_16: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(primals_12, -1)
        unsqueeze_17: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_16, -1);  unsqueeze_16 = None
        unsqueeze_18: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(mul_6, -1);  mul_6 = None
        unsqueeze_19: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_18, -1);  unsqueeze_18 = None
        sub_2: "f32[128, 160, 16, 16]" = torch.ops.aten.sub.Tensor(cat, unsqueeze_17);  unsqueeze_17 = None
        mul_7: "f32[128, 160, 16, 16]" = torch.ops.aten.mul.Tensor(sub_2, unsqueeze_19);  sub_2 = unsqueeze_19 = None
        unsqueeze_20: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(primals_14, -1)
        unsqueeze_21: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_20, -1);  unsqueeze_20 = None
        mul_8: "f32[128, 160, 16, 16]" = torch.ops.aten.mul.Tensor(mul_7, unsqueeze_21);  mul_7 = unsqueeze_21 = None
        unsqueeze_22: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(primals_15, -1);  primals_15 = None
        unsqueeze_23: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_22, -1);  unsqueeze_22 = None
        add_5: "f32[128, 160, 16, 16]" = torch.ops.aten.add.Tensor(mul_8, unsqueeze_23);  mul_8 = unsqueeze_23 = None
        relu_2: "f32[128, 160, 16, 16]" = torch.ops.aten.relu.default(add_5);  add_5 = None
        convolution_2: "f32[128, 80, 16, 16]" = torch.ops.aten.convolution.default(relu_2, primals_16, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        avg_pool2d: "f32[128, 80, 8, 8]" = torch.ops.aten.avg_pool2d.default(convolution_2, [2, 2], [2, 2])

        # File: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/repro_model_y4.py:18 in forward, code: return torch.cat([self.branch(x), x], dim=1)
        add_6: "f32[80]" = torch.ops.aten.add.Tensor(primals_18, 1e-05)
        sqrt_3: "f32[80]" = torch.ops.aten.sqrt.default(add_6);  add_6 = None
        reciprocal_3: "f32[80]" = torch.ops.aten.reciprocal.default(sqrt_3);  sqrt_3 = None
        mul_9: "f32[80]" = torch.ops.aten.mul.Tensor(reciprocal_3, 1);  reciprocal_3 = None
        unsqueeze_24: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(primals_17, -1)
        unsqueeze_25: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_24, -1);  unsqueeze_24 = None
        unsqueeze_26: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(mul_9, -1);  mul_9 = None
        unsqueeze_27: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_26, -1);  unsqueeze_26 = None
        sub_3: "f32[128, 80, 8, 8]" = torch.ops.aten.sub.Tensor(avg_pool2d, unsqueeze_25);  unsqueeze_25 = None
        mul_10: "f32[128, 80, 8, 8]" = torch.ops.aten.mul.Tensor(sub_3, unsqueeze_27);  sub_3 = unsqueeze_27 = None
        unsqueeze_28: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(primals_19, -1)
        unsqueeze_29: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_28, -1);  unsqueeze_28 = None
        mul_11: "f32[128, 80, 8, 8]" = torch.ops.aten.mul.Tensor(mul_10, unsqueeze_29);  mul_10 = unsqueeze_29 = None
        unsqueeze_30: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(primals_20, -1);  primals_20 = None
        unsqueeze_31: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_30, -1);  unsqueeze_30 = None
        add_7: "f32[128, 80, 8, 8]" = torch.ops.aten.add.Tensor(mul_11, unsqueeze_31);  mul_11 = unsqueeze_31 = None
        relu_3: "f32[128, 80, 8, 8]" = torch.ops.aten.relu.default(add_7);  add_7 = None
        convolution_3: "f32[128, 32, 8, 8]" = torch.ops.aten.convolution.default(relu_3, primals_21, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_8: "f32[32]" = torch.ops.aten.add.Tensor(primals_23, 1e-05)
        sqrt_4: "f32[32]" = torch.ops.aten.sqrt.default(add_8);  add_8 = None
        reciprocal_4: "f32[32]" = torch.ops.aten.reciprocal.default(sqrt_4);  sqrt_4 = None
        mul_12: "f32[32]" = torch.ops.aten.mul.Tensor(reciprocal_4, 1);  reciprocal_4 = None
        unsqueeze_32: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(primals_22, -1)
        unsqueeze_33: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_32, -1);  unsqueeze_32 = None
        unsqueeze_34: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(mul_12, -1);  mul_12 = None
        unsqueeze_35: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_34, -1);  unsqueeze_34 = None
        sub_4: "f32[128, 32, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_33);  unsqueeze_33 = None
        mul_13: "f32[128, 32, 8, 8]" = torch.ops.aten.mul.Tensor(sub_4, unsqueeze_35);  sub_4 = unsqueeze_35 = None
        unsqueeze_36: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(primals_24, -1)
        unsqueeze_37: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_36, -1);  unsqueeze_36 = None
        mul_14: "f32[128, 32, 8, 8]" = torch.ops.aten.mul.Tensor(mul_13, unsqueeze_37);  mul_13 = unsqueeze_37 = None
        unsqueeze_38: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(primals_25, -1);  primals_25 = None
        unsqueeze_39: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_38, -1);  unsqueeze_38 = None
        add_9: "f32[128, 32, 8, 8]" = torch.ops.aten.add.Tensor(mul_14, unsqueeze_39);  mul_14 = unsqueeze_39 = None
        relu_4: "f32[128, 32, 8, 8]" = torch.ops.aten.relu.default(add_9);  add_9 = None
        convolution_4: "f32[128, 16, 8, 8]" = torch.ops.aten.convolution.default(relu_4, primals_26, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1)
        cat_1: "f32[128, 96, 8, 8]" = torch.ops.aten.cat.default([convolution_4, avg_pool2d], 1);  convolution_4 = None
        add_10: "f32[96]" = torch.ops.aten.add.Tensor(primals_28, 1e-05)
        sqrt_5: "f32[96]" = torch.ops.aten.sqrt.default(add_10);  add_10 = None
        reciprocal_5: "f32[96]" = torch.ops.aten.reciprocal.default(sqrt_5);  sqrt_5 = None
        mul_15: "f32[96]" = torch.ops.aten.mul.Tensor(reciprocal_5, 1);  reciprocal_5 = None
        unsqueeze_40: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(primals_27, -1)
        unsqueeze_41: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_40, -1);  unsqueeze_40 = None
        unsqueeze_42: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(mul_15, -1);  mul_15 = None
        unsqueeze_43: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_42, -1);  unsqueeze_42 = None
        sub_5: "f32[128, 96, 8, 8]" = torch.ops.aten.sub.Tensor(cat_1, unsqueeze_41);  unsqueeze_41 = None
        mul_16: "f32[128, 96, 8, 8]" = torch.ops.aten.mul.Tensor(sub_5, unsqueeze_43);  sub_5 = unsqueeze_43 = None
        unsqueeze_44: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(primals_29, -1)
        unsqueeze_45: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_44, -1);  unsqueeze_44 = None
        mul_17: "f32[128, 96, 8, 8]" = torch.ops.aten.mul.Tensor(mul_16, unsqueeze_45);  mul_16 = unsqueeze_45 = None
        unsqueeze_46: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(primals_30, -1);  primals_30 = None
        unsqueeze_47: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_46, -1);  unsqueeze_46 = None
        add_11: "f32[128, 96, 8, 8]" = torch.ops.aten.add.Tensor(mul_17, unsqueeze_47);  mul_17 = unsqueeze_47 = None
        relu_5: "f32[128, 96, 8, 8]" = torch.ops.aten.relu.default(add_11);  add_11 = None
        convolution_5: "f32[128, 32, 8, 8]" = torch.ops.aten.convolution.default(relu_5, primals_31, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_12: "f32[32]" = torch.ops.aten.add.Tensor(primals_33, 1e-05)
        sqrt_6: "f32[32]" = torch.ops.aten.sqrt.default(add_12);  add_12 = None
        reciprocal_6: "f32[32]" = torch.ops.aten.reciprocal.default(sqrt_6);  sqrt_6 = None
        mul_18: "f32[32]" = torch.ops.aten.mul.Tensor(reciprocal_6, 1);  reciprocal_6 = None
        unsqueeze_48: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(primals_32, -1)
        unsqueeze_49: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_48, -1);  unsqueeze_48 = None
        unsqueeze_50: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(mul_18, -1);  mul_18 = None
        unsqueeze_51: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_50, -1);  unsqueeze_50 = None
        sub_6: "f32[128, 32, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_49);  unsqueeze_49 = None
        mul_19: "f32[128, 32, 8, 8]" = torch.ops.aten.mul.Tensor(sub_6, unsqueeze_51);  sub_6 = unsqueeze_51 = None
        unsqueeze_52: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(primals_34, -1)
        unsqueeze_53: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_52, -1);  unsqueeze_52 = None
        mul_20: "f32[128, 32, 8, 8]" = torch.ops.aten.mul.Tensor(mul_19, unsqueeze_53);  mul_19 = unsqueeze_53 = None
        unsqueeze_54: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(primals_35, -1);  primals_35 = None
        unsqueeze_55: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_54, -1);  unsqueeze_54 = None
        add_13: "f32[128, 32, 8, 8]" = torch.ops.aten.add.Tensor(mul_20, unsqueeze_55);  mul_20 = unsqueeze_55 = None
        relu_6: "f32[128, 32, 8, 8]" = torch.ops.aten.relu.default(add_13);  add_13 = None
        convolution_6: "f32[128, 16, 8, 8]" = torch.ops.aten.convolution.default(relu_6, primals_36, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1)
        cat_2: "f32[128, 112, 8, 8]" = torch.ops.aten.cat.default([convolution_6, cat_1], 1);  convolution_6 = None
        add_14: "f32[112]" = torch.ops.aten.add.Tensor(primals_38, 1e-05)
        sqrt_7: "f32[112]" = torch.ops.aten.sqrt.default(add_14);  add_14 = None
        reciprocal_7: "f32[112]" = torch.ops.aten.reciprocal.default(sqrt_7);  sqrt_7 = None
        mul_21: "f32[112]" = torch.ops.aten.mul.Tensor(reciprocal_7, 1);  reciprocal_7 = None
        unsqueeze_56: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(primals_37, -1)
        unsqueeze_57: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_56, -1);  unsqueeze_56 = None
        unsqueeze_58: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(mul_21, -1);  mul_21 = None
        unsqueeze_59: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_58, -1);  unsqueeze_58 = None
        sub_7: "f32[128, 112, 8, 8]" = torch.ops.aten.sub.Tensor(cat_2, unsqueeze_57);  unsqueeze_57 = None
        mul_22: "f32[128, 112, 8, 8]" = torch.ops.aten.mul.Tensor(sub_7, unsqueeze_59);  sub_7 = unsqueeze_59 = None
        unsqueeze_60: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(primals_39, -1)
        unsqueeze_61: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_60, -1);  unsqueeze_60 = None
        mul_23: "f32[128, 112, 8, 8]" = torch.ops.aten.mul.Tensor(mul_22, unsqueeze_61);  mul_22 = unsqueeze_61 = None
        unsqueeze_62: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(primals_40, -1);  primals_40 = None
        unsqueeze_63: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_62, -1);  unsqueeze_62 = None
        add_15: "f32[128, 112, 8, 8]" = torch.ops.aten.add.Tensor(mul_23, unsqueeze_63);  mul_23 = unsqueeze_63 = None
        relu_7: "f32[128, 112, 8, 8]" = torch.ops.aten.relu.default(add_15);  add_15 = None
        convolution_7: "f32[128, 32, 8, 8]" = torch.ops.aten.convolution.default(relu_7, primals_41, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_16: "f32[32]" = torch.ops.aten.add.Tensor(primals_43, 1e-05)
        sqrt_8: "f32[32]" = torch.ops.aten.sqrt.default(add_16);  add_16 = None
        reciprocal_8: "f32[32]" = torch.ops.aten.reciprocal.default(sqrt_8);  sqrt_8 = None
        mul_24: "f32[32]" = torch.ops.aten.mul.Tensor(reciprocal_8, 1);  reciprocal_8 = None
        unsqueeze_64: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(primals_42, -1)
        unsqueeze_65: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_64, -1);  unsqueeze_64 = None
        unsqueeze_66: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(mul_24, -1);  mul_24 = None
        unsqueeze_67: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_66, -1);  unsqueeze_66 = None
        sub_8: "f32[128, 32, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_65);  unsqueeze_65 = None
        mul_25: "f32[128, 32, 8, 8]" = torch.ops.aten.mul.Tensor(sub_8, unsqueeze_67);  sub_8 = unsqueeze_67 = None
        unsqueeze_68: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(primals_44, -1)
        unsqueeze_69: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_68, -1);  unsqueeze_68 = None
        mul_26: "f32[128, 32, 8, 8]" = torch.ops.aten.mul.Tensor(mul_25, unsqueeze_69);  mul_25 = unsqueeze_69 = None
        unsqueeze_70: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(primals_45, -1);  primals_45 = None
        unsqueeze_71: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_70, -1);  unsqueeze_70 = None
        add_17: "f32[128, 32, 8, 8]" = torch.ops.aten.add.Tensor(mul_26, unsqueeze_71);  mul_26 = unsqueeze_71 = None
        relu_8: "f32[128, 32, 8, 8]" = torch.ops.aten.relu.default(add_17);  add_17 = None
        convolution_8: "f32[128, 16, 8, 8]" = torch.ops.aten.convolution.default(relu_8, primals_46, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1)
        cat_3: "f32[128, 128, 8, 8]" = torch.ops.aten.cat.default([convolution_8, cat_2], 1);  convolution_8 = None
        add_18: "f32[128]" = torch.ops.aten.add.Tensor(primals_48, 1e-05)
        sqrt_9: "f32[128]" = torch.ops.aten.sqrt.default(add_18);  add_18 = None
        reciprocal_9: "f32[128]" = torch.ops.aten.reciprocal.default(sqrt_9);  sqrt_9 = None
        mul_27: "f32[128]" = torch.ops.aten.mul.Tensor(reciprocal_9, 1);  reciprocal_9 = None
        unsqueeze_72: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(primals_47, -1)
        unsqueeze_73: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_72, -1);  unsqueeze_72 = None
        unsqueeze_74: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(mul_27, -1);  mul_27 = None
        unsqueeze_75: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_74, -1);  unsqueeze_74 = None
        sub_9: "f32[128, 128, 8, 8]" = torch.ops.aten.sub.Tensor(cat_3, unsqueeze_73);  unsqueeze_73 = None
        mul_28: "f32[128, 128, 8, 8]" = torch.ops.aten.mul.Tensor(sub_9, unsqueeze_75);  sub_9 = unsqueeze_75 = None
        unsqueeze_76: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(primals_49, -1)
        unsqueeze_77: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_76, -1);  unsqueeze_76 = None
        mul_29: "f32[128, 128, 8, 8]" = torch.ops.aten.mul.Tensor(mul_28, unsqueeze_77);  mul_28 = unsqueeze_77 = None
        unsqueeze_78: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(primals_50, -1);  primals_50 = None
        unsqueeze_79: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_78, -1);  unsqueeze_78 = None
        add_19: "f32[128, 128, 8, 8]" = torch.ops.aten.add.Tensor(mul_29, unsqueeze_79);  mul_29 = unsqueeze_79 = None
        relu_9: "f32[128, 128, 8, 8]" = torch.ops.aten.relu.default(add_19);  add_19 = None
        convolution_9: "f32[128, 32, 8, 8]" = torch.ops.aten.convolution.default(relu_9, primals_51, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_20: "f32[32]" = torch.ops.aten.add.Tensor(primals_53, 1e-05)
        sqrt_10: "f32[32]" = torch.ops.aten.sqrt.default(add_20);  add_20 = None
        reciprocal_10: "f32[32]" = torch.ops.aten.reciprocal.default(sqrt_10);  sqrt_10 = None
        mul_30: "f32[32]" = torch.ops.aten.mul.Tensor(reciprocal_10, 1);  reciprocal_10 = None
        unsqueeze_80: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(primals_52, -1)
        unsqueeze_81: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_80, -1);  unsqueeze_80 = None
        unsqueeze_82: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(mul_30, -1);  mul_30 = None
        unsqueeze_83: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_82, -1);  unsqueeze_82 = None
        sub_10: "f32[128, 32, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_81);  unsqueeze_81 = None
        mul_31: "f32[128, 32, 8, 8]" = torch.ops.aten.mul.Tensor(sub_10, unsqueeze_83);  sub_10 = unsqueeze_83 = None
        unsqueeze_84: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(primals_54, -1)
        unsqueeze_85: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_84, -1);  unsqueeze_84 = None
        mul_32: "f32[128, 32, 8, 8]" = torch.ops.aten.mul.Tensor(mul_31, unsqueeze_85);  mul_31 = unsqueeze_85 = None
        unsqueeze_86: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(primals_55, -1);  primals_55 = None
        unsqueeze_87: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_86, -1);  unsqueeze_86 = None
        add_21: "f32[128, 32, 8, 8]" = torch.ops.aten.add.Tensor(mul_32, unsqueeze_87);  mul_32 = unsqueeze_87 = None
        relu_10: "f32[128, 32, 8, 8]" = torch.ops.aten.relu.default(add_21);  add_21 = None
        convolution_10: "f32[128, 16, 8, 8]" = torch.ops.aten.convolution.default(relu_10, primals_56, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1)
        cat_4: "f32[128, 144, 8, 8]" = torch.ops.aten.cat.default([convolution_10, cat_3], 1);  convolution_10 = None
        add_22: "f32[144]" = torch.ops.aten.add.Tensor(primals_58, 1e-05)
        sqrt_11: "f32[144]" = torch.ops.aten.sqrt.default(add_22);  add_22 = None
        reciprocal_11: "f32[144]" = torch.ops.aten.reciprocal.default(sqrt_11);  sqrt_11 = None
        mul_33: "f32[144]" = torch.ops.aten.mul.Tensor(reciprocal_11, 1);  reciprocal_11 = None
        unsqueeze_88: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(primals_57, -1)
        unsqueeze_89: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_88, -1);  unsqueeze_88 = None
        unsqueeze_90: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(mul_33, -1);  mul_33 = None
        unsqueeze_91: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_90, -1);  unsqueeze_90 = None
        sub_11: "f32[128, 144, 8, 8]" = torch.ops.aten.sub.Tensor(cat_4, unsqueeze_89);  unsqueeze_89 = None
        mul_34: "f32[128, 144, 8, 8]" = torch.ops.aten.mul.Tensor(sub_11, unsqueeze_91);  sub_11 = unsqueeze_91 = None
        unsqueeze_92: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(primals_59, -1)
        unsqueeze_93: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_92, -1);  unsqueeze_92 = None
        mul_35: "f32[128, 144, 8, 8]" = torch.ops.aten.mul.Tensor(mul_34, unsqueeze_93);  mul_34 = unsqueeze_93 = None
        unsqueeze_94: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(primals_60, -1);  primals_60 = None
        unsqueeze_95: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_94, -1);  unsqueeze_94 = None
        add_23: "f32[128, 144, 8, 8]" = torch.ops.aten.add.Tensor(mul_35, unsqueeze_95);  mul_35 = unsqueeze_95 = None
        relu_11: "f32[128, 144, 8, 8]" = torch.ops.aten.relu.default(add_23);  add_23 = None
        convolution_11: "f32[128, 32, 8, 8]" = torch.ops.aten.convolution.default(relu_11, primals_61, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_24: "f32[32]" = torch.ops.aten.add.Tensor(primals_63, 1e-05)
        sqrt_12: "f32[32]" = torch.ops.aten.sqrt.default(add_24);  add_24 = None
        reciprocal_12: "f32[32]" = torch.ops.aten.reciprocal.default(sqrt_12);  sqrt_12 = None
        mul_36: "f32[32]" = torch.ops.aten.mul.Tensor(reciprocal_12, 1);  reciprocal_12 = None
        unsqueeze_96: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(primals_62, -1)
        unsqueeze_97: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_96, -1);  unsqueeze_96 = None
        unsqueeze_98: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(mul_36, -1);  mul_36 = None
        unsqueeze_99: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_98, -1);  unsqueeze_98 = None
        sub_12: "f32[128, 32, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_97);  unsqueeze_97 = None
        mul_37: "f32[128, 32, 8, 8]" = torch.ops.aten.mul.Tensor(sub_12, unsqueeze_99);  sub_12 = unsqueeze_99 = None
        unsqueeze_100: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(primals_64, -1)
        unsqueeze_101: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_100, -1);  unsqueeze_100 = None
        mul_38: "f32[128, 32, 8, 8]" = torch.ops.aten.mul.Tensor(mul_37, unsqueeze_101);  mul_37 = unsqueeze_101 = None
        unsqueeze_102: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(primals_65, -1);  primals_65 = None
        unsqueeze_103: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_102, -1);  unsqueeze_102 = None
        add_25: "f32[128, 32, 8, 8]" = torch.ops.aten.add.Tensor(mul_38, unsqueeze_103);  mul_38 = unsqueeze_103 = None
        relu_12: "f32[128, 32, 8, 8]" = torch.ops.aten.relu.default(add_25);  add_25 = None
        convolution_12: "f32[128, 16, 8, 8]" = torch.ops.aten.convolution.default(relu_12, primals_66, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1)
        cat_5: "f32[128, 160, 8, 8]" = torch.ops.aten.cat.default([convolution_12, cat_4], 1);  convolution_12 = None
        add_26: "f32[160]" = torch.ops.aten.add.Tensor(primals_68, 1e-05)
        sqrt_13: "f32[160]" = torch.ops.aten.sqrt.default(add_26);  add_26 = None
        reciprocal_13: "f32[160]" = torch.ops.aten.reciprocal.default(sqrt_13);  sqrt_13 = None
        mul_39: "f32[160]" = torch.ops.aten.mul.Tensor(reciprocal_13, 1);  reciprocal_13 = None
        unsqueeze_104: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(primals_67, -1)
        unsqueeze_105: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_104, -1);  unsqueeze_104 = None
        unsqueeze_106: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(mul_39, -1);  mul_39 = None
        unsqueeze_107: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_106, -1);  unsqueeze_106 = None
        sub_13: "f32[128, 160, 8, 8]" = torch.ops.aten.sub.Tensor(cat_5, unsqueeze_105);  unsqueeze_105 = None
        mul_40: "f32[128, 160, 8, 8]" = torch.ops.aten.mul.Tensor(sub_13, unsqueeze_107);  sub_13 = unsqueeze_107 = None
        unsqueeze_108: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(primals_69, -1)
        unsqueeze_109: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_108, -1);  unsqueeze_108 = None
        mul_41: "f32[128, 160, 8, 8]" = torch.ops.aten.mul.Tensor(mul_40, unsqueeze_109);  mul_40 = unsqueeze_109 = None
        unsqueeze_110: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(primals_70, -1);  primals_70 = None
        unsqueeze_111: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_110, -1);  unsqueeze_110 = None
        add_27: "f32[128, 160, 8, 8]" = torch.ops.aten.add.Tensor(mul_41, unsqueeze_111);  mul_41 = unsqueeze_111 = None
        relu_13: "f32[128, 160, 8, 8]" = torch.ops.aten.relu.default(add_27);  add_27 = None
        convolution_13: "f32[128, 32, 8, 8]" = torch.ops.aten.convolution.default(relu_13, primals_71, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_28: "f32[32]" = torch.ops.aten.add.Tensor(primals_73, 1e-05)
        sqrt_14: "f32[32]" = torch.ops.aten.sqrt.default(add_28);  add_28 = None
        reciprocal_14: "f32[32]" = torch.ops.aten.reciprocal.default(sqrt_14);  sqrt_14 = None
        mul_42: "f32[32]" = torch.ops.aten.mul.Tensor(reciprocal_14, 1);  reciprocal_14 = None
        unsqueeze_112: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(primals_72, -1)
        unsqueeze_113: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_112, -1);  unsqueeze_112 = None
        unsqueeze_114: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(mul_42, -1);  mul_42 = None
        unsqueeze_115: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_114, -1);  unsqueeze_114 = None
        sub_14: "f32[128, 32, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_113);  unsqueeze_113 = None
        mul_43: "f32[128, 32, 8, 8]" = torch.ops.aten.mul.Tensor(sub_14, unsqueeze_115);  sub_14 = unsqueeze_115 = None
        unsqueeze_116: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(primals_74, -1)
        unsqueeze_117: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_116, -1);  unsqueeze_116 = None
        mul_44: "f32[128, 32, 8, 8]" = torch.ops.aten.mul.Tensor(mul_43, unsqueeze_117);  mul_43 = unsqueeze_117 = None
        unsqueeze_118: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(primals_75, -1);  primals_75 = None
        unsqueeze_119: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_118, -1);  unsqueeze_118 = None
        add_29: "f32[128, 32, 8, 8]" = torch.ops.aten.add.Tensor(mul_44, unsqueeze_119);  mul_44 = unsqueeze_119 = None
        relu_14: "f32[128, 32, 8, 8]" = torch.ops.aten.relu.default(add_29);  add_29 = None
        convolution_14: "f32[128, 16, 8, 8]" = torch.ops.aten.convolution.default(relu_14, primals_76, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1)
        cat_6: "f32[128, 176, 8, 8]" = torch.ops.aten.cat.default([convolution_14, cat_5], 1);  convolution_14 = None

        # No stacktrace found for following nodes
        add_30: "f32[176]" = torch.ops.aten.add.Tensor(primals_78, 1e-05)
        sqrt_15: "f32[176]" = torch.ops.aten.sqrt.default(add_30);  add_30 = None
        reciprocal_15: "f32[176]" = torch.ops.aten.reciprocal.default(sqrt_15);  sqrt_15 = None
        mul_45: "f32[176]" = torch.ops.aten.mul.Tensor(reciprocal_15, 1);  reciprocal_15 = None
        unsqueeze_120: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(primals_77, -1)
        unsqueeze_121: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_120, -1);  unsqueeze_120 = None
        unsqueeze_122: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(mul_45, -1);  mul_45 = None
        unsqueeze_123: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_122, -1);  unsqueeze_122 = None
        sub_15: "f32[128, 176, 8, 8]" = torch.ops.aten.sub.Tensor(cat_6, unsqueeze_121);  unsqueeze_121 = None
        mul_46: "f32[128, 176, 8, 8]" = torch.ops.aten.mul.Tensor(sub_15, unsqueeze_123);  sub_15 = unsqueeze_123 = None
        unsqueeze_124: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(primals_79, -1)
        unsqueeze_125: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_124, -1);  unsqueeze_124 = None
        mul_47: "f32[128, 176, 8, 8]" = torch.ops.aten.mul.Tensor(mul_46, unsqueeze_125);  mul_46 = unsqueeze_125 = None
        unsqueeze_126: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(primals_80, -1);  primals_80 = None
        unsqueeze_127: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_126, -1);  unsqueeze_126 = None
        add_31: "f32[128, 176, 8, 8]" = torch.ops.aten.add.Tensor(mul_47, unsqueeze_127);  mul_47 = unsqueeze_127 = None
        relu_15: "f32[128, 176, 8, 8]" = torch.ops.aten.relu.default(add_31);  add_31 = None
        convolution_15: "f32[128, 88, 8, 8]" = torch.ops.aten.convolution.default(relu_15, primals_81, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        avg_pool2d_1: "f32[128, 88, 4, 4]" = torch.ops.aten.avg_pool2d.default(convolution_15, [2, 2], [2, 2])

        # File: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/repro_model_y4.py:18 in forward, code: return torch.cat([self.branch(x), x], dim=1)
        add_32: "f32[88]" = torch.ops.aten.add.Tensor(primals_83, 1e-05)
        sqrt_16: "f32[88]" = torch.ops.aten.sqrt.default(add_32);  add_32 = None
        reciprocal_16: "f32[88]" = torch.ops.aten.reciprocal.default(sqrt_16);  sqrt_16 = None
        mul_48: "f32[88]" = torch.ops.aten.mul.Tensor(reciprocal_16, 1);  reciprocal_16 = None
        unsqueeze_128: "f32[88, 1]" = torch.ops.aten.unsqueeze.default(primals_82, -1)
        unsqueeze_129: "f32[88, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_128, -1);  unsqueeze_128 = None
        unsqueeze_130: "f32[88, 1]" = torch.ops.aten.unsqueeze.default(mul_48, -1);  mul_48 = None
        unsqueeze_131: "f32[88, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_130, -1);  unsqueeze_130 = None
        sub_16: "f32[128, 88, 4, 4]" = torch.ops.aten.sub.Tensor(avg_pool2d_1, unsqueeze_129);  unsqueeze_129 = None
        mul_49: "f32[128, 88, 4, 4]" = torch.ops.aten.mul.Tensor(sub_16, unsqueeze_131);  sub_16 = unsqueeze_131 = None
        unsqueeze_132: "f32[88, 1]" = torch.ops.aten.unsqueeze.default(primals_84, -1)
        unsqueeze_133: "f32[88, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_132, -1);  unsqueeze_132 = None
        mul_50: "f32[128, 88, 4, 4]" = torch.ops.aten.mul.Tensor(mul_49, unsqueeze_133);  mul_49 = unsqueeze_133 = None
        unsqueeze_134: "f32[88, 1]" = torch.ops.aten.unsqueeze.default(primals_85, -1);  primals_85 = None
        unsqueeze_135: "f32[88, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_134, -1);  unsqueeze_134 = None
        add_33: "f32[128, 88, 4, 4]" = torch.ops.aten.add.Tensor(mul_50, unsqueeze_135);  mul_50 = unsqueeze_135 = None
        relu_16: "f32[128, 88, 4, 4]" = torch.ops.aten.relu.default(add_33);  add_33 = None
        convolution_16: "f32[128, 32, 4, 4]" = torch.ops.aten.convolution.default(relu_16, primals_86, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_34: "f32[32]" = torch.ops.aten.add.Tensor(primals_88, 1e-05)
        sqrt_17: "f32[32]" = torch.ops.aten.sqrt.default(add_34);  add_34 = None
        reciprocal_17: "f32[32]" = torch.ops.aten.reciprocal.default(sqrt_17);  sqrt_17 = None
        mul_51: "f32[32]" = torch.ops.aten.mul.Tensor(reciprocal_17, 1);  reciprocal_17 = None
        unsqueeze_136: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(primals_87, -1)
        unsqueeze_137: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_136, -1);  unsqueeze_136 = None
        unsqueeze_138: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(mul_51, -1);  mul_51 = None
        unsqueeze_139: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_138, -1);  unsqueeze_138 = None
        sub_17: "f32[128, 32, 4, 4]" = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_137);  unsqueeze_137 = None
        mul_52: "f32[128, 32, 4, 4]" = torch.ops.aten.mul.Tensor(sub_17, unsqueeze_139);  sub_17 = unsqueeze_139 = None
        unsqueeze_140: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(primals_89, -1)
        unsqueeze_141: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_140, -1);  unsqueeze_140 = None
        mul_53: "f32[128, 32, 4, 4]" = torch.ops.aten.mul.Tensor(mul_52, unsqueeze_141);  mul_52 = unsqueeze_141 = None
        unsqueeze_142: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(primals_90, -1);  primals_90 = None
        unsqueeze_143: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_142, -1);  unsqueeze_142 = None
        add_35: "f32[128, 32, 4, 4]" = torch.ops.aten.add.Tensor(mul_53, unsqueeze_143);  mul_53 = unsqueeze_143 = None
        relu_17: "f32[128, 32, 4, 4]" = torch.ops.aten.relu.default(add_35);  add_35 = None
        convolution_17: "f32[128, 16, 4, 4]" = torch.ops.aten.convolution.default(relu_17, primals_91, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1)
        cat_7: "f32[128, 104, 4, 4]" = torch.ops.aten.cat.default([convolution_17, avg_pool2d_1], 1);  convolution_17 = None
        return (cat_7, primals_1, primals_2, primals_3, primals_4, primals_6, primals_7, primals_8, primals_9, primals_11, primals_12, primals_13, primals_14, primals_16, primals_17, primals_18, primals_19, primals_21, primals_22, primals_23, primals_24, primals_26, primals_27, primals_28, primals_29, primals_31, primals_32, primals_33, primals_34, primals_36, primals_37, primals_38, primals_39, primals_41, primals_42, primals_43, primals_44, primals_46, primals_47, primals_48, primals_49, primals_51, primals_52, primals_53, primals_54, primals_56, primals_57, primals_58, primals_59, primals_61, primals_62, primals_63, primals_64, primals_66, primals_67, primals_68, primals_69, primals_71, primals_72, primals_73, primals_74, primals_76, primals_77, primals_78, primals_79, primals_81, primals_82, primals_83, primals_84, primals_86, primals_87, primals_88, primals_89, primals_91, relu, convolution, relu_1, cat, relu_2, convolution_2, avg_pool2d, relu_3, convolution_3, relu_4, cat_1, relu_5, convolution_5, relu_6, cat_2, relu_7, convolution_7, relu_8, cat_3, relu_9, convolution_9, relu_10, cat_4, relu_11, convolution_11, relu_12, cat_5, relu_13, convolution_13, relu_14, cat_6, relu_15, convolution_15, avg_pool2d_1, relu_16, convolution_16, relu_17)
