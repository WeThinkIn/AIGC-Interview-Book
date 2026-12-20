# 1996. 游戏中弱角色的数量

[力扣中国站原题](https://leetcode.cn/problems/the-number-of-weak-characters-in-the-game/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

统计同时在攻击和防御上都严格弱于某个其他角色的人数。

## 攻击降序、防御升序扫描更强角色

按攻击力从高到低排序，同攻击力按防御力升序排列。维护先前最大的防御力，若严格高于当前值则计为弱角色。

## 为什么成立

之前看到的攻击力都不低于当前。若攻击相同，因组内防御升序，之前的防御也不会严格更高。故超过当前防御的历史值必来自攻击也更高的角色。

## Python 3 实现

```python
class Solution:
    def numberOfWeakCharacters(self, properties):
        order = sorted(properties, key=lambda p: (-p[0], p[1]))
        ans = best = 0
        for _, v in order:
            if v < best:
                ans += 1
            else:
                best = v
        return ans
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

两个属性中的任何一个相等都不能形成严格优势。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
