# 384. 打乱数组

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/384/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 从前向后扩展均匀排列

初始只放第一个元素。加入第 i 个元素时，从 0 到 i 的所有位置等概率选择插入点，把该位置原有的元素移到末尾。每个长度为 i+1 的排列都有唯一的前一状态和插入点，概率为 1/(i+1)!。重置时复制原始数组，洗牌和重置的时间均为 O(n)，保存初始序列需 O(n) 空间。

该 Python 3 版本已通过 1 组公开样例和 46 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
from random import randrange


class Solution:
    def __init__(self, nums):
        self.initial = nums.copy()

    def reset(self):
        return self.initial.copy()

    def shuffle(self):
        values = self.initial
        out = values[:1]
        for i in range(1, len(values)):
            j = randrange(i + 1)
            if i == j:
                out.append(values[i])
            else:
                out.append(out[j])
                out[j] = values[i]
        return out
```
