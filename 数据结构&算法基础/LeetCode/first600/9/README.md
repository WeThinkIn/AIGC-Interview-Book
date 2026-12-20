# 9. 回文数

简单 · 算法 · [原题](https://leetcode.cn/problems/palindrome-number/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../8/README.md) · [下一题](../10/README.md)

判断十进制整数从左向右和从右向左读是否相同。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/palindrome-number/submissions/764033113/) | 11515/11515 | 5 ms | 74.79% | 19.1 MB | 36.60% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 反转低位直到两段相遇

每次把原数的最后一位移到 suffix 末尾。剩余前缀不再大于已翻转后缀时停止，比较两段是否相等，或者后缀去掉一位后是否相等。

### 为什么成立

偶数位回文会在左右各取一半时相等，奇数位回文多移出一位中点。两种相等关系也都可以直接拼出回文。d 为十进制位数。

时间复杂度为 `O(d)`，辅助空间为 `O(1)`。

### 边界条件

末尾是零的正整数若是回文就得以零开头，应先排除。整数 0 自身仍是回文。

### Python 3

```python
class Solution:
    def isPalindrome(self, x: int) -> bool:
        if x < 0 or (x and x % 10 == 0):
            return False
        suffix = 0
        while x > suffix:
            x, last = divmod(x, 10)
            suffix = 10 * suffix + last
        return x == suffix or x == suffix // 10
```

## C++ 与 Java 的实现细节

仅翻转十进制表示的后半段，奇数位时忽略中间一位。负数和非零末尾为零的数提前排除。时间 O(位数)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool isPalindrome(int x) {
        if (x < 0 || (x != 0 && x % 10 == 0)) return false;
        int tail = 0;
        while (x > tail) {
            tail = 10 * tail + x % 10;
            x /= 10;
        }
        return x == tail || x == tail / 10;
    }
};
```

### Java

```java
class Solution {
    public boolean isPalindrome(int x) {
        if (x < 0 || (x != 0 && x % 10 == 0))
            return false;
        int tail = 0;
        while (x > tail) {
            tail = 10 * tail + x % 10;
            x /= 10;
        }
        return x == tail || x == tail / 10;
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
