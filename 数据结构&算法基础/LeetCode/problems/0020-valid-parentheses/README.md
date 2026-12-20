# 20. 有效的括号

[力扣中国站原题](https://leetcode.cn/problems/valid-parentheses/) · 简单 · 栈 · [主实现](solution.py) · [对照实现](alternative.py) · [同类题](../../Hot100.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比相同，内存击败百分比更高。[本题判题记录](https://leetcode.cn/problems/valid-parentheses/submissions/764026327/)已核对 103/103 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 83.63%。 [查看同语言对比](../../官方判题.md)

输入只含三种括号。每个右括号都应闭合最近一个尚未配对、类型相同的左括号。

## 栈顶记录下一个应出现的右括号

合法串中的括号总是成对出现，长度为奇数时可以直接返回 `False`。长度为偶数时从左往右扫描。遇到左括号，把与它配对的右括号压栈。读到右括号时，它必须等于栈顶，匹配后再继续。最后检查栈是否为空。

读到 `([)]` 的前两个字符后，栈从底到顶是 `)` 和 `]`。第三个字符为 `)`，不能跳过 `]` 去和栈底配对，否则两对括号会交叉。

## 为什么成立

读完一个仍可能合法的前缀时，栈从顶到底正好是结束当前各层嵌套所需的闭合顺序。新开一层必须最先闭合，正好对应压栈。空栈收到右括号、闭合顺序不符，都无法由后缀修复。扫描完毕时，空栈表示所有层都已闭合。

## Python 3 实现

完整实现可直接在对应题目的 Python 3 编辑器中使用。

```python
class Solution:
    def isValid(self, s: str) -> bool:
        if len(s) & 1:
            return False
        closing = {'(': ')', '[': ']', '{': '}'}
        expected = []
        for char in s:
            if char in closing:
                expected.append(closing[char])
            elif not expected or expected.pop() != char:
                return False
        return not expected
```

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

最坏情况下每个字符入栈一次，或者出栈一次。偶数个左括号连续出现时栈长可达输入长度。奇数长度分支只查看字符串长度，所需时间和空间都是常数。

可对照[另一种写法](alternative.py)，直接保存左括号，遇到右括号再查映射。 该版本的[官方记录](https://leetcode.cn/problems/valid-parentheses/submissions/764026327/)显示运行时间击败 100.00%，内存击败 83.63%。

## 对照实现 · 把实际读到的左括号保存在栈中

右括号出现时查表，得到应当匹配的左括号，与栈顶比较。这种写法便于在报错时保留未闭合左括号的信息。每个括号只处理一次，时间 O(n)，最坏辅助空间 O(n)。

```python
class Solution:
    def isValid(self, s: str) -> bool:
        pairs = {')': '(', ']': '[', '}': '{'}
        stack = []
        for char in s:
            opening = pairs.get(char)
            if opening is None:
                stack.append(char)
            elif not stack or stack.pop() != opening:
                return False
        return not stack
```

## 边界与验证

左右括号数量相同仍可能非法，例如 `)(` 和 `([)]`。本地遍历六种符号组成的所有 1 至 6 位串，用反复消去相邻匹配对的方法核对结果。

主实现已通过本地测试。力扣中国站官方通过。 [提交 764025724](https://leetcode.cn/problems/valid-parentheses/submissions/764025724/) 的运行时间击败 100.00%，内存击败 78.97%。 [查看验证记录](verification.json)

[回到题解目录](../../README.md) · [两种实现的本地对比](../../本地对比.md) · [复习相关原理](../../../02_线性数据结构高频考点.md#q-010)
