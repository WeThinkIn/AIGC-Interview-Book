# 2566. 替换一个数字后的最大差值

[力扣中国站原题](https://leetcode.cn/problems/maximum-difference-by-remapping-a-digit/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

两次独立地将一种数字全部映射到另一数字，求可得到的最大差值。

## 优先改变最高的可改数位

最大值把第一个非九的数字全部换成九，最小值把首位数字全部换成零。

## 为什么成立

较高位的一单位差超过所有较低位能弥补的差距。选择第一个可以改善的数位并把它变到极端，同时也决定该数字其余位置的变化。

## Python 3 实现

```python
class Solution:
    def minMaxDifference(self, num):
        s = str(num)
        x = next((c for c in s if c != "9"), "9")
        return int(s.replace(x, "9")) - int(s.replace(s[0], "0"))
```

时间为 O(d)，d 为数字位数，辅助空间为 O(d)。

## 边界与验证

允许前导零。原数全由九组成时，最大值可以保持不变。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
