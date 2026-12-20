# 443. 压缩字符串

中等 · 算法 · [原题](https://leetcode.cn/problems/string-compression/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../442/README.md) · [下一题](../444/README.md)

压缩字符数组中连续相同的字符，把字符与大于一的重复次数写回原数组，返回有效长度。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/string-compression/submissions/764049652/) | 78/78 | 1 ms | 58.58% | 19.2 MB | 40.32% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/string-compression/submissions/764160257/) | 78/78 | 1 ms | 58.85% | 19.2 MB | 33.41% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 读指针扫描连续段，写指针原地压缩

先定位一段的结尾，写入该段字符，再用从高到低的十进制位权逐位写入次数。读指针继续处理下一段。

### 为什么成立

长度为一的段写一个字符。长度至少为二时，字符加次数的总长度不超过原段长度，所以写指针永远不会覆盖未扫描的输入。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

次数为一不写数字。只需保证返回长度对应的前缀正确，无须清理数组尾部。

### Python 3 · 基础解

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

## 先写入计数的低位，再原地翻转数字段

扫描每一段相同字符并写入该字符。段长超过一时，从个位向高位依次取余写入，再只翻转刚写下的计数部分。

长度大于一的段压缩后占一个字符和若干计数位，总长度不超过原段，因此写指针不会覆盖待读区。

时间为 O(n)，辅助空间为 O(1)。单个字符不写次数。数字部分只在原数组内交换，不需要临时字符串。

### Python 3 · 对照解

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

## C++ 与 Java 的实现细节

读指针定位连续段的终点，写指针写入字符和次数。次数按低位到高位写到原数组，再局部翻转。压缩后长度不会超过原段长度，不会覆盖未读数据。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int compress(vector<char>& chars) {
        int write = 0;
        for (int i = 0; i < chars.size();) {
            int j = i + 1;
            while (j < chars.size() && chars[j] == chars[i])
                ++j;
            chars[write++] = chars[i];
            int count = j - i;
            if (count > 1) {
                int start = write;
                while (count > 0) {
                    chars[write++] = (char)('0' + count % 10);
                    count /= 10;
                }
                for (int l = start, r = write - 1; l < r; l++, r--) {
                    char t = chars[l];
                    chars[l] = chars[r];
                    chars[r] = t;
                }
            }
            i = j;
        }
        return write;
    }
};
```

### Java

```java
class Solution {
    public int compress(char[] chars) {
        int write = 0;
        for (int i = 0; i < chars.length;) {
            int j = i + 1;
            while (j < chars.length && chars[j] == chars[i])
                ++j;
            chars[write++] = chars[i];
            int count = j - i;
            if (count > 1) {
                int start = write;
                while (count > 0) {
                    chars[write++] = (char) ('0' + count % 10);
                    count /= 10;
                }
                for (int l = start, r = write - 1; l < r; l++, r--) {
                    char t = chars[l];
                    chars[l] = chars[r];
                    chars[r] = t;
                }
            }
            i = j;
        }
        return write;
    }
}
```

## 本地复核

基础解 通过 3 + 65 组、对照解 通过 3 + 65 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
