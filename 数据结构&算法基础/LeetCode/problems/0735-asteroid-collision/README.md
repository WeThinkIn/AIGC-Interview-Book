# 735. 小行星碰撞

[力扣中国站原题](https://leetcode.cn/problems/asteroid-collision/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/asteroid-collision/submissions/764155834/)已核对 276/276 个用例。运行时间 4 ms，击败 **84.14%**，内存 19.9 MB，击败 98.39%。 [查看同语言对比](../../官方判题.md)

一列大小和方向已知的行星以相同速度运动，求所有碰撞结束后的剩余序列。

## 只在相向移动的边界处理碰撞

栈维护前缀已经稳定的结果。新元素向左而栈顶向右时才会碰撞，按照两者大小决定谁被移除。

## 为什么成立

稳定前缀内部不会再发生碰撞。新元素只能从最右端逐个改变这一前缀，每个旧元素至多入栈和出栈各一次。

## Python 3 实现

```python
class Solution:
    def asteroidCollision(self, asteroids):
        stack = []
        for x in asteroids:
            while x < 0 and stack and stack[-1] > 0:
                if stack[-1] < -x:
                    stack.pop()
                    continue
                if stack[-1] == -x:
                    stack.pop()
                break
            else:
                stack.append(x)
        return stack
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

同样大小且方向相反时两个都要消失。循环正常结束时才表示新元素仍然存在。

本地通过 4 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 数组 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
