# 1128. 等价多米诺骨牌对的数量

[力扣中国站原题](https://leetcode.cn/problems/number-of-equivalent-domino-pairs/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

骨牌可交换两端，统计等价的不同下标对数量。

## 将骨牌两端按大小规范编码

将较小数字放在十位，较大数字放在个位，使用固定大小的频次数组。每次先累加旧频次再登记当前牌。

## 为什么成立

两端点数均为一位正整数，规范编码相同恰好表示两牌等价。每对牌只会在第二张出现时被计算。

## Python 3 实现

```python
class Solution:
    def numEquivDominoPairs(self, dominoes):
        count = [0] * 100
        ans = 0
        for a, b in dominoes:
            key = a * 10 + b if a <= b else b * 10 + a
            ans += count[key]
            count[key] += 1
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

相同的两个点数不会产生两种不同朝向。所有牌都相同时可得到 n(n−1)/2 对。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
