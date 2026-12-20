# 2103. 环和杆

[力扣中国站原题](https://leetcode.cn/problems/rings-and-rods/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

每个环由颜色与杆编号描述，统计集齐三种颜色的杆数。

## 每根杆用三位记录已有颜色

为红绿蓝分配互不相同的二进制位，逐对读入颜色和杆号，在对应杆的掩码上置位，最后统计掩码为七的杆。

## 为什么成立

按位或能保留所有曾经出现的颜色并自动忽略重复。三个低位都为一正好说明三种颜色全部齐全。

## Python 3 实现

```python
class Solution:
    def countPoints(self, rings):
        colors = {"R": 1, "G": 2, "B": 4}
        rods = [0] * 10
        for i in range(0, len(rings), 2):
            rods[int(rings[i + 1])] |= colors[rings[i]]
        return rods.count(7)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

杆号范围为零到九，同色环出现多次不增加颜色种类。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
