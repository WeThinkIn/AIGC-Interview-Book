# 1904. 你完成的完整对局数

[力扣中国站原题](https://leetcode.cn/problems/the-number-of-full-rounds-you-have-played/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

每场对局在固定刻钟开始且持续十五分钟，求在线期间能完整参加的对局数。

## 把登录与退出时刻向内对齐到整刻钟

把两端换算为分钟。跨过午夜时给退出时刻增加一天，开始向上取整到下个刻钟，结束向下取整到最近的刻钟。

## 为什么成立

完整对局必须在登录之后或同时开始，也必须在退出之前或同时结束。两个对齐后的刻钟编号之差正是完整区间数。

## Python 3 实现

```python
class Solution:
    def numberOfRounds(self, loginTime, logoutTime):
        def minutes(s):
            return int(s[:2]) * 60 + int(s[-2:])

        l = minutes(loginTime)
        r = minutes(logoutTime)
        if r < l:
            r += 1440
        return max(0, r // 15 - (l + 14) // 15)
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

两个时刻落在同一刻钟内部时可能算出负差，结果应截为零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
