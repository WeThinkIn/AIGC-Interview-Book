# LCR 091. 粉刷房子

[力扣中国站原题](https://leetcode.cn/problems/JEj789/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

为相邻房屋选不同颜色，求三种颜色下的最低总费用。

## 上一间的颜色决定本次可用的前缀代价

用三个数保存前一间房分别采用三种颜色的最低累计费用。为当前颜色加上另外两种结尾中的较小费用。

## 为什么成立

除紧邻的颜色外，更早的选择不会影响当前房间是否合法。对固定的末色只保留最便宜的合法前缀即可。

## Python 3 实现

```python
class Solution:
    def minCost(self, costs):
        a = b = c = 0
        for x, y, z in costs:
            a, b, c = x + min(b, c), y + min(a, c), z + min(a, b)
        return min(a, b, c)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

三个新状态同时计算，避免刚更新的数被当作上一间房的费用。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
