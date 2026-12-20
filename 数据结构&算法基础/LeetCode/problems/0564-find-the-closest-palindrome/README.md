# 564. 寻找最近的回文数

[力扣中国站原题](https://leetcode.cn/problems/find-the-closest-palindrome/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/find-the-closest-palindrome/submissions/764148021/)已核对 232/232 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 91.67%。 [查看同语言对比](../../官方判题.md)

找与输入最接近且不等于自身的回文整数，等距时取较小者。

## 镜像相邻前缀并补齐进退位边界

把前半段及其前后相邻值各镜像一次，再加入位数少一位的全九和位数多一位的最小回文。

## 为什么成立

同一位数的回文唯一由前半段决定，且随前缀严格递增。最近的同位数回文只能来自当前或相邻前缀；跨位数时只需考虑最接近的两个边界。

## Python 3 实现

```python
class Solution:
    def nearestPalindromic(self, n):
        length = len(n)
        half = (length + 1) // 2
        prefix = int(n[:half])
        value = int(n)
        choices = {10 ** (length - 1) - 1, 10**length + 1}
        for x in (prefix - 1, prefix, prefix + 1):
            left = str(x)
            if len(left) == half:
                choices.add(int(left + left[: length // 2][::-1]))
        choices.discard(value)
        return str(min(choices, key=lambda x: (abs(x - value), x)))
```

时间为 O(d)，按题设至多十八位，辅助空间为 O(d)。

## 边界与验证

奇数长度的中位不参与镜像。去掉原数后按距离、数值排序，输入一时能得到零。

本地通过 2 组公开输入和 66 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
