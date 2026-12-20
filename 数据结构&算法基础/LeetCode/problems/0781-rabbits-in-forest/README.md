# 781. 森林中的兔子

[力扣中国站原题](https://leetcode.cn/problems/rabbits-in-forest/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

已知部分个体报告了有多少与自己颜色相同的其他个体，求可能的最小总数量。

## 按回答分组并向上取整

回答 x 的个体所属颜色组大小必为 x+1，将相同回答尽量装进完整的颜色组，末组不足也按整组计数。

## 为什么成立

不同回答不可能对应同一颜色。每组至多容纳 x+1 个相同回答，向上取整得到组数下界，给最后一组补足未回答者就能达到这个下界。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def numRabbits(self, answers):
        total = 0
        for x, count in Counter(answers).items():
            total += (count + x) // (x + 1) * (x + 1)
        return total
```

时间为 O(n) 期望，辅助空间为 O(d)，d 为不同回答数。

## 边界与验证

回答零表示该颜色只有自己，每个这样的回答都要单独计入。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
