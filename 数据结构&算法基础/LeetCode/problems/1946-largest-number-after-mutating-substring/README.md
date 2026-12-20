# 1946. 子字符串突变后可能得到的最大整数

[力扣中国站原题](https://leetcode.cn/problems/largest-number-after-mutating-substring/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

最多选择一段连续数字，逐位按映射表替换，求能得到的最大等长数字串。

## 从最早能变大的位置开始，一直改到首次变小之前

未开始时跳过所有不会增大的位。首次严格增大时开始替换，此后允许穿过映射不变的位置，直到下一位会变小就结束。

## 为什么成立

等长数字按高位优先比较。最早的严格提升胜过任何更靠后的改进。区间开始后，若遇到严格变小的位置，停在这里之前总优于继续替换。

## Python 3 实现

```python
class Solution:
    def maximumNumber(self, num, change):
        out = list(num)
        started = False
        for i, c in enumerate(out):
            v = ord(c) - 48
            if change[v] > v:
                started = True
                out[i] = str(change[v])
            elif started and change[v] < v:
                break
        return "".join(out)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

映射相等时不应终止正在进行的区间，这能保留后面继续增大的机会。结果可能带前导零，直接处理字符串。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
