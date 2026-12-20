# 443. 压缩字符串

[力扣中国站原题](https://leetcode.cn/problems/string-compression/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0401-0500.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/string-compression/submissions/764160257/)已核对 78/78 个用例。运行时间 1 ms，击败 **58.85%**，内存 19.2 MB，击败 33.41%。 [查看同语言对比](../../官方判题.md)

压缩字符数组中连续相同的字符，把字符与大于一的重复次数写回原数组，返回有效长度。

## 读指针扫描连续段，写指针原地压缩

先定位一段的结尾，写入该段字符，再用从高到低的十进制位权逐位写入次数。读指针继续处理下一段。

## 为什么成立

长度为一的段写一个字符。长度至少为二时，字符加次数的总长度不超过原段长度，所以写指针永远不会覆盖未扫描的输入。

## Python 3 实现

```python
class Solution:
    def compress(self, chars):
        write = i = 0
        while i < len(chars):
            j = i + 1
            while j < len(chars) and chars[j] == chars[i]:
                j += 1
            chars[write] = chars[i]
            write += 1
            count = j - i
            if count > 1:
                power = 1
                while power * 10 <= count:
                    power *= 10
                while power:
                    digit, count = divmod(count, power)
                    chars[write] = chr(48 + digit)
                    write += 1
                    power //= 10
            i = j
        return write
```

时间为 O(n)，辅助空间为 O(1)。

## 对照实现 · 先写入计数的低位，再原地翻转数字段

扫描每一段相同字符并写入该字符。段长超过一时，从个位向高位依次取余写入，再只翻转刚写下的计数部分。

长度大于一的段压缩后占一个字符和若干计数位，总长度不超过原段，因此写指针不会覆盖待读区。

时间为 O(n)，辅助空间为 O(1)。单个字符不写次数。数字部分只在原数组内交换，不需要临时字符串。

```python
class Solution:
    def compress(self, chars):
        i = write = 0
        while i < len(chars):
            x = chars[i]
            start = i
            while i < len(chars) and chars[i] == x:
                i += 1
            chars[write] = x
            write += 1
            count = i - start
            if count < 2:
                continue
            left = write
            while count:
                count, digit = divmod(count, 10)
                chars[write] = chr(48 + digit)
                write += 1
            right = write - 1
            while left < right:
                chars[left], chars[right] = chars[right], chars[left]
                left += 1
                right -= 1
        return write
```

## 边界与验证

次数为一不写数字。只需保证返回长度对应的前缀正确，无须清理数组尾部。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
