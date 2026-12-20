# 2351. 第一个出现两次的字母

[力扣中国站原题](https://leetcode.cn/problems/first-letter-to-appear-twice/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

找到第二次出现位置最靠前的字母。

## 在第二次遇到字母的瞬间返回

顺序扫描并用集合保存此前出现过的字符，第一个已经在集合中的字符就是答案。

## 为什么成立

在返回前，所有已扫描位置都是各自字符的首次出现。第一个命中的位置必然是全串最早的第二次出现，且没有其他字符能在相同位置命中。

## Python 3 实现

```python
class Solution:
    def repeatedCharacter(self, s):
        seen = set()
        for c in s:
            if c in seen:
                return c
            seen.add(c)
```

时间为 O(n)，辅助空间为 O(Σ)，Σ 为字母表大小。

## 边界与验证

题目保证至少有一个重复字符。比较的是第二次出现的位置，首次出现得早并不一定获选。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
