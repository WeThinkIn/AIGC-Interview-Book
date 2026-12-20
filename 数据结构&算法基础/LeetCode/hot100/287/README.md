# 287. 寻找重复数

Hot 100 · 第 100 题 · 技巧

中等 · 算法 · [原题](https://leetcode.cn/problems/find-the-duplicate-number/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../31/README.md)

找出数组中重复出现的那个整数。

**数据范围与要求**　数组含 n+1 项，1 ≤ n ≤ 100,000，每项都在 1 到 n 之间。只有一个数重复，次数可能超过两次。不能修改输入，须用常数额外空间，线性时间是进阶目标。

Python 3 本次推荐[第三解](extended.py)。与内存击败率最高的版本相比，时间击败率高 39.60 个百分点，内存击败率低 34.76 个百分点。若优先内存，可看[基础解](main.py)。

C++ 本次推荐[第三解](extended.cpp)。与内存击败率最高的版本相比，时间击败率高 22.62 个百分点，内存击败率低 9.32 个百分点。表中同为 99.99% 的内存击败率，展开后为基础解 99.9866%、对照解 99.9864%。若优先内存，可看[基础解](solution.cpp)。

Java 本次推荐[基础解](Solution.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/find-the-duplicate-number/submissions/764031328/) | 59/59 | 30 ms | 60.35% | 32.9 MB | 68.34% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/find-the-duplicate-number/submissions/764236084/) | 59/59 | 48 ms | 17.93% | 32.9 MB | 62.52% |
| [Python 3 · 第三解](extended.py) | [官网通过](https://leetcode.cn/problems/find-the-duplicate-number/submissions/764237920/) | 59/59 | 5 ms | 99.95% | 33 MB | 33.58% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/find-the-duplicate-number/submissions/764185214/) | 59/59 | 4 ms | 57.52% | 63.4 MB | 99.99% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/find-the-duplicate-number/submissions/764236099/) | 59/59 | 4 ms | 57.63% | 63.4 MB | 99.99% |
| [C++ · 第三解](extended.cpp) | [官网通过](https://leetcode.cn/problems/find-the-duplicate-number/submissions/764237939/) | 59/59 | 1 ms | 80.14% | 63.5 MB | 90.67% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/find-the-duplicate-number/submissions/764185285/) | 59/59 | 4 ms | 97.23% | 81.2 MB | 59.63% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/find-the-duplicate-number/submissions/764236123/) | 59/59 | 5 ms | 26.42% | 81.5 MB | 6.71% |

</div>

## 把数组看成从下标到数值的函数图

从下标零出发，下一位置由 nums[i] 决定。快慢指针分别走两步和一步，相遇后再从零放出一个指针，让它与相遇点的指针同步前进。

### 手推一例

输入为 `nums = [3,1,3,4,2]`。

输出 `3`。

从下标 0 依次走到 3、4、2，再回到 3。下标 0 和 2 都指向 3，环入口就是重复的值。整个过程只读取数组。

### 为什么成立

零没有入边，从零出发一定先经过一段非环路径再进入环。入口同时有来自路径和来自环的两条入边，因而它对应重复值。相遇时慢指针走过的距离为环长整数倍，换头后会在入口再次相遇。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

重复值可以出现两次以上。对数组求和再减去 1 到 n 的总和并不总能得到重复值。

### 如何选解法

题面要求输入保持不变且只用常数额外空间，因此不能把访问标记写回数组，也不能另开集合。从下标 0 开始沿数值指向的下标走，入口有来自环内和环外的两个前驱。快慢指针法和先求周期再对齐都只需线性时间。若用总和之差推测重复值，还须检查这个数确实重复。一个数字出现三次以上时，缺失的数字也会影响总和。

### Python 3 · 基础解

```python
class Solution:
    def findDuplicate(self, nums):
        slow = fast = 0
        while True:
            slow = nums[slow]
            fast = nums[nums[fast]]
            if slow == fast:
                break
        entry = 0
        while entry != slow:
            entry, slow = nums[entry], nums[slow]
        return entry
```

## Python 3 · 把找环入口拆成测周期与对齐

用倍增区间寻找一次环内相遇，得到环长。再将一个指针从零位置先走环长步，两个指针同步移动，第一次相等的位置就是环入口，也就是重复值。对函数图只访问线性次边，时间 O(n)，辅助空间 O(1)，不改动数组。

### Python 3 · 对照解

```python
class Solution:
    def findDuplicate(self, nums):
        anchor = 0
        probe = nums[0]
        power = period = 1
        while anchor != probe:
            if period == power:
                anchor = probe
                power *= 2
                period = 0
            probe = nums[probe]
            period += 1
        slow = fast = 0
        for _ in range(period):
            fast = nums[fast]
        while slow != fast:
            slow = nums[slow]
            fast = nums[fast]
        return slow
```

## Python 3 · 先核实总和之差，不能确认时再找环入口

如果重复值只出现两次，从总和中减掉 1 到 n 的和，差值就是答案。若它出现三次或更多次，可能有数缺失，差值就不一定正确。例如 [1,2,2,2,4] 的差值为 1，而重复值为 2。因此先检查差值是否在范围内并至少出现两次。题目保证只有一种数重复，一旦核实即可返回。否则从下标 0 出发，用快慢指针寻找环入口。数组保持不变，最坏时间 O(n)，辅助空间 O(1)。求和与计数都交给 Python 内建函数，差值无法确认时会多出一到两次扫描。

### Python 3 · 第三解

```python
class Solution:
    def findDuplicate(self, nums):
        n = len(nums) - 1
        candidate = sum(nums) - n * (n + 1) // 2
        if 1 <= candidate <= n and nums.count(candidate) > 1:
            return candidate
        slow = nums[0]
        fast = nums[slow]
        while slow != fast:
            slow = nums[slow]
            fast = nums[nums[fast]]
        entry = 0
        while entry != slow:
            entry, slow = nums[entry], nums[slow]
        return entry
```

## C++ 与 Java 的实现细节

把下标到元素值视为指向下一节点的映射。从零号下标出发，入环节点同时拥有环外与环内前驱，对应重复值。时间 O(n)，空间 O(1)，保持输入不变。

### C++ · 基础解

```cpp
class Solution {
public:
    int findDuplicate(vector<int>& nums) {
        int slow = 0, fast = 0;
        do {
            slow = nums[slow];
            fast = nums[nums[fast]];
        } while (slow != fast);
        slow = 0;
        while (slow != fast) {
            slow = nums[slow];
            fast = nums[fast];
        }
        return slow;
    }
};
```

## C++ · 按倍增区间检测函数图的周期

把下标 x 的后继定义成 nums[x]。锚点和移动指针相遇时，两者相隔的步数是环长。先把一个指针向前移动一个周期，再与另一个指针从零下标同步推进。第一次相遇的入口有两个不同前驱，对应重复值。时间 O(n)，辅助空间 O(1)，数组只读。

### C++ · 对照解

```cpp
class Solution {
public:
    int findDuplicate(vector<int>& nums) {
        int anchor = 0, fast = nums[0], power = 1, period = 1;
        while (anchor != fast) {
            if (power == period) {
                anchor = fast;
                period = 0;
                power *= 2;
            }
            fast = nums[fast];
            ++period;
        }
        int slow = 0;
        fast = 0;
        while (period-- > 0)
            fast = nums[fast];
        while (slow != fast) {
            slow = nums[slow];
            fast = nums[fast];
        }
        return slow;
    }
};
```

## C++ · 先核实总和之差，不能确认时再找环入口

如果重复值只出现两次，从总和中减掉 1 到 n 的和，差值就是答案。若它出现三次或更多次，可能有数缺失，差值就不一定正确。例如 [1,2,2,2,4] 的差值为 1，而重复值为 2。因此先检查差值是否在范围内并至少出现两次。题目保证只有一种数重复，一旦核实即可返回。否则从下标 0 出发，用快慢指针寻找环入口。数组保持不变，最坏时间 O(n)，辅助空间 O(1)。总和与乘积均使用 64 位整数，顺序扫描时一旦发现第二次命中便返回。

### C++ · 第三解

```cpp
class Solution {
public:
    int findDuplicate(vector<int>& nums) {
        const long long n = nums.size() - 1;
        const long long candidate = accumulate(nums.begin(), nums.end(), 0LL) - n * (n + 1) / 2;
        if (candidate >= 1 && candidate <= n) {
            const int value = static_cast<int>(candidate);
            int hits = 0;
            for (int x : nums)
                if (x == value && ++hits == 2) return value;
        }
        int slow = nums[0], fast = nums[slow];
        while (slow != fast) {
            slow = nums[slow];
            fast = nums[nums[fast]];
        }
        int entry = 0;
        while (entry != slow) {
            entry = nums[entry];
            slow = nums[slow];
        }
        return entry;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int findDuplicate(int[] nums) {
        int slow = 0, fast = 0;
        do {
            slow = nums[slow];
            fast = nums[nums[fast]];
        } while (slow != fast);
        slow = 0;
        while (slow != fast) {
            slow = nums[slow];
            fast = nums[fast];
        }
        return slow;
    }
}
```

## Java · 按倍增区间检测函数图的周期

把下标 x 的后继定义成 nums[x]。锚点和移动指针相遇时，两者相隔的步数是环长。先把一个指针向前移动一个周期，再与另一个指针从零下标同步推进。第一次相遇的入口有两个不同前驱，对应重复值。时间 O(n)，辅助空间 O(1)，数组只读。

### Java · 对照解

```java
class Solution {
    public int findDuplicate(int[] nums) {
        int anchor = 0, fast = nums[0], power = 1, period = 1;
        while (anchor != fast) {
            if (power == period) {
                anchor = fast;
                period = 0;
                power *= 2;
            }
            fast = nums[fast];
            ++period;
        }
        int slow = 0;
        fast = 0;
        while (period-- > 0)
            fast = nums[fast];
        while (slow != fast) {
            slow = nums[slow];
            fast = nums[fast];
        }
        return slow;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、Python 3 · 第三解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、C++ · 第三解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 5,841 组输入用于[专项测试](../check_ordered.py)。在 Hot 100 目录运行 `python3 -B check_ordered.py --only 287` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
