# 1736. 替换隐藏数字得到的最晚时间

[力扣中国站原题](https://leetcode.cn/problems/latest-time-by-replacing-hidden-digits/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

补全二十四小时制时间中的问号，使时间尽量晚。

## 从时十位开始选择仍可补全的最大数字

小时个位允许时优先填二十点段，否则填十点段。再按小时十位选个位上限，分钟十位和个位分别最多是五和九。

## 为什么成立

时间格式固定，先比较小时，再比较分钟。每一位选择能使剩余部分仍合法的最大值，任何降低该位的方案都更早。

## Python 3 实现

```python
class Solution:
    def maximumTime(self, time):
        a, b, _, c, d = time
        if a == "?":
            a = "2" if b == "?" or b < "4" else "1"
        if b == "?":
            b = "3" if a == "2" else "9"
        return a + b + ":" + ("5" if c == "?" else c) + ("9" if d == "?" else d)
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

小时个位已确定为四到九时十位不能为二。已有数字一律保留。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
