# LCR 180. 文件组合

[力扣中国站原题](https://leetcode.cn/problems/he-wei-sde-lian-xu-zheng-shu-xu-lie-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

列出所有和为目标值的连续正整数序列，每段至少含两个数，并按首项升序返回。

## 枚举文件段长度，反解连续编号的首项

长度 d 的连续正整数最小和为 d(d+1)/2。由此得到长度上界。从最长段往下枚举，用等差数列求和公式反解首项，整除时直接生成结果。

## 为什么成立

长度固定后首项唯一。合法长度不超过上界，首项一定为正。长度越大，满足相同总和所需的首项越小，倒序枚举长度就能得到所需顺序。T 为目标，L 为输出元素总数。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def fileCombination(self, target):
        out = []
        for length in range((isqrt(8 * target + 1) - 1) // 2, 1, -1):
            start, r = divmod(2 * target - length * (length - 1), 2 * length)
            if not r:
                out.append(list(range(start, start + length)))
        return out
```

时间为 O(√T+L)，辅助空间为 O(1) 不含输出。

## 边界与验证

最小长度是二。用整数平方根和整除判断，避免浮点精度影响临界长度。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 双指针 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
