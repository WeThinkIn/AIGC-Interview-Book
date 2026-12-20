# 936. 戳印序列

[力扣中国站原题](https://leetcode.cn/problems/stamping-the-sequence/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

从全是问号的字符串开始，使用同一印章反复覆盖，求能得到目标字符串的盖章位置序列。

## 逆向擦除已经满足条件的印章窗口

从最终字符串倒推。记录各窗口还有多少位置与印章不符，并为每个位置记录受它阻碍的窗口。一个窗口没有冲突时就擦除整段，通知因此解除冲突的其他窗口。

## 为什么成立

可擦除的窗口能作为剩余操作中的最后一步。擦掉字符只会放宽其他窗口的要求，若目标可达，这一过程不会提前停住。把擦除顺序翻转即为可行答案。

## Python 3 实现

```python
class Solution:
    def movesToStamp(self, stamp, target):
        m, n = len(stamp), len(target)
        waiting = [[] for _ in target]
        missing = [0] * (n - m + 1)
        ready = []
        for i in range(n - m + 1):
            for j, c in enumerate(stamp, i):
                if target[j] != c:
                    waiting[j].append(i)
                    missing[i] += 1
            if missing[i] == 0:
                ready.append(i)
        erased = bytearray(n)
        moves = []
        while ready:
            start = ready.pop()
            changed = False
            for j in range(start, start + m):
                if erased[j]:
                    continue
                erased[j] = 1
                changed = True
                for i in waiting[j]:
                    missing[i] -= 1
                    if missing[i] == 0:
                        ready.append(i)
            if changed:
                moves.append(start)
        return moves[::-1] if all(erased) else []
```

时间为 O(nm)，辅助空间为 O(nm)。

## 边界与验证

每步至少擦掉一个新位置，输出至多 n 步。若仍有字符无法擦除则无解。m 为印章长度，n 为目标长度。

本地通过 2 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 贪心 · 队列 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
