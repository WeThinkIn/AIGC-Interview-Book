# LCP 23. 魔术排列

[力扣中国站原题](https://leetcode.cn/problems/er94lq/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

每轮把偶数位置的牌移到奇数位置之前，再取走固定数量的牌，判断目标排列是否能得到。

## 由首轮最长公共前缀锁定每轮取牌数量

直接写出第一次洗牌后的次序。它与目标的最长相同前缀长度就是要验证的 k。随后只需按这一种取法模拟所有剩余轮次。

## 为什么成立

若首次取走 k 张后还剩至少两张，下一轮首张必为剩余牌中的第二张，与第一次洗牌的第 k+1 张不同，故公共前缀恰有 k 张。若只剩一张，直接一次取完等价。

## Python 3 实现

```python
class Solution:
    def isMagic(self, target: list[int]) -> bool:
        n = len(target)
        deck = list(range(2, n + 1, 2)) + list(range(1, n + 1, 2))
        k = 0
        while k < n and deck[k] == target[k]:
            k += 1
        if k == 0:
            return False
        offset = k
        deck = deck[k:]
        while deck:
            deck = deck[1::2] + deck[::2]
            if deck[:k] != target[offset : offset + k]:
                return False
            deck = deck[k:]
            offset += k
        return True
```

时间为 O(n²/k + n)，辅助空间为 O(n)。

## 边界与验证

首项就不同意味着不存在合法正整数 k。最后不足 k 张时，仍要先洗牌再取完。

本地通过 2 组公开输入和 6153 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

队列 · 数组 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
