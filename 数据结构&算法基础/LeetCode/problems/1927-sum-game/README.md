# 1927. 求和游戏

[力扣中国站原题](https://leetcode.cn/problems/sum-game/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

两人交替把问号替换为数字，先手希望左右半段数字和不同，判断先手能否必胜。

## 把每个问号按九的一半折算为平衡点

把已知数字乘二，每个问号暂记为九，比较左右两边的总量。若相等则后手能守住平衡，否则先手能保证不等。

## 为什么成立

平衡时问号总数为偶数，可将同侧问号配对并填互补数字，异侧配对填相同数字，后手总能回应。若初始不平衡，先手每回合都可让差向已有方向扩大九，后手至多抵消九，无法消去初始差。

## Python 3 实现

```python
class Solution:
    def sumGame(self, num):
        diff = 0
        half = len(num) // 2
        for i, c in enumerate(num):
            value = 9 if c == "?" else int(c) * 2
            diff += value if i < half else -value
        return diff != 0
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

问号为奇数时折算差为奇数，不会误判为平衡。没有问号时直接比较两段数字和。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数学 · 字符串 · 博弈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
