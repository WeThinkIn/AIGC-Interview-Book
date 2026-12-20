# 202. 快乐数

简单 · 算法 · [原题](https://leetcode.cn/problems/happy-number/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../201/README.md) · [下一题](../203/README.md)

反复替换为十进制各位的平方和，判断能否到达 1。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/happy-number/submissions/764042192/) | 423/423 | 2 ms | 41.59% | 19.1 MB | 45.08% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/happy-number/submissions/764145122/) | 423/423 | 0 ms | 100.00% | 19.1 MB | 35.35% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 数位平方和序列上的快慢指针

让两个游标分别前进一轮与两轮。快游标到达 1 即成功，否则两个游标相遇说明进入循环。

### 为什么成立

输入至多十位，首次变换后不超过 810，此后处在有限集合内。每个数只有唯一后继，有限状态下必会成环，环上相对步长为一的游标必然相遇。

时间复杂度为 `O(log(n+1))，按题设整数范围`，辅助空间为 `O(1)`。

### 边界条件

1 的后继仍是 1。两指针在 1 相遇也应返回真。

### Python 3 · 基础解

```python
class Solution:
    def isHappy(self, n):
        def step(x):
            s = 0
            while x:
                x, d = divmod(x, 10)
                s += d * d
            return s

        slow, fast = n, step(n)
        while fast != 1 and fast != slow:
            slow = step(slow)
            fast = step(step(fast))
        return fast == 1
```

## 用访问集合识别重复的数位平方和

用十项查表计算数字平方，用集合记下经历的每个整数。遇见一或相同的数就结束。

变换是确定的，第一次出现重复值时，之后的所有值都会循环。至多十位的输入在一步后不超过 810，循环或到达一必定发生。

时间为 O(log(n+1))，辅助空间为 32 位输入下 O(1)。以集合空间换取每一轮只做一次数位变换。初值为一时不需要变换。

### Python 3 · 对照解

```python
class Solution:
    def isHappy(self, n):
        seen = set()
        squares = (0, 1, 4, 9, 16, 25, 36, 49, 64, 81)
        while n != 1 and n not in seen:
            seen.add(n)
            total = 0
            while n:
                n, d = divmod(n, 10)
                total += squares[d]
            n = total
        return n == 1
```

## C++ 与 Java 的实现细节

平方和映射会迅速进入有限范围。快慢指针判定循环，相遇值是一就能到达固定点。首次转换 O(位数)，后续在小范围内迭代，辅助空间 O(1)。

### C++

```cpp
class Solution {
    int nextValue(int n) {
        int sum = 0;
        while (n > 0) {
            int x = n % 10;
            n /= 10;
            sum += x * x;
        }
        return sum;
    }

public:
    bool isHappy(int n) {
        int slow = n, fast = n;
        do {
            slow = nextValue(slow);
            fast = nextValue(nextValue(fast));
        } while (slow != fast);
        return slow == 1;
    }
};
```

### Java

```java
class Solution {
    int nextValue(int n) {
        int sum = 0;
        while (n > 0) {
            int x = n % 10;
            n /= 10;
            sum += x * x;
        }
        return sum;
    }
    public boolean isHappy(int n) {
        int slow = n, fast = n;
        do {
            slow = nextValue(slow);
            fast = nextValue(nextValue(fast));
        } while (slow != fast);
        return slow == 1;
    }
}
```

## 本地复核

基础解 通过 2 + 100 组、对照解 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
