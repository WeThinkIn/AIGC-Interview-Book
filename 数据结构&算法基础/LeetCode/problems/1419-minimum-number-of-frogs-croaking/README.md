# 1419. 数青蛙

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-frogs-croaking/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

把混合声音拆成完整的 croak，求能发出该声音的最少青蛙数。

## 维护各发音阶段的等待数和并发峰值

遇到起音就开始一次发声，后续每个字母都从前一阶段取出一只青蛙，末音结束后释放它。记录同时发声的最大数量。

## 为什么成立

需要前一阶段却无人等待时无法合法衔接。所有合法发声中，每个前缀内起音减末音都是正在发声的数量，峰值给出下界。优先复用已结束的青蛙即可达到该下界。

## Python 3 实现

```python
class Solution:
    def minNumberOfFrogs(self, croakOfFrogs):
        stage = {x: i for i, x in enumerate("croak")}
        counts = [0] * 4
        active = best = 0
        for c in croakOfFrogs:
            j = stage[c]
            if j:
                if not counts[j - 1]:
                    return -1
                counts[j - 1] -= 1
            else:
                active += 1
                best = max(best, active)
            if j < 4:
                counts[j] += 1
            else:
                active -= 1
        return -1 if active else best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

结尾若仍有青蛙未发完全部五个音，应返回负一。同一只青蛙可以连续发声。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
