# 2160. 拆分数位后四位数字的最小和

[力扣中国站原题](https://leetcode.cn/problems/minimum-sum-of-four-digit-number-after-splitting-digits/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

用给定四个数位构成两个正数或零，允许前导零，求两数的最小和。

## 把较小的两个数位放在十位

把四个数位升序排列，让较小的两个各承担十位权重，较大的两个各承担个位权重。

## 为什么成立

若拆成三位和一位，可把百位移到另一数的十位，和不会变大。两个两位数中把较小数字分给较大权重，可以通过交换逐次降低或保持总和。

## Python 3 实现

```python
class Solution:
    def minimumSum(self, num):
        a, b, c, d = sorted(map(int, str(num)))
        return 10 * (a + b) + c + d
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

零也参加排序，放在十位就等价于前导零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数学 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
