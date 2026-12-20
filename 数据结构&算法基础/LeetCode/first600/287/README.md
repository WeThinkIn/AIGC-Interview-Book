# 287. 寻找重复数

中等 · 算法 · [原题](https://leetcode.cn/problems/find-the-duplicate-number/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../286/README.md) · [下一题](../288/README.md)

长度为 n+1 的数组中，每项位于 1 到 n，只有一个数重复。要求不改数组并使用常数额外空间。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/find-the-duplicate-number/submissions/764031328/) | 59/59 | 30 ms | 60.35% | 32.9 MB | 68.34% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 把数组看成从下标到数值的函数图

从下标零出发，下一位置由 nums[i] 决定。快慢指针分别走两步和一步，相遇后再从零放出一个指针，让它与相遇点的指针同步前进。

### 为什么成立

零没有入边，从零出发一定先经过一段非环路径再进入环。入口同时有来自路径和来自环的两条入边，因而它对应重复值。相遇时慢指针走过的距离为环长整数倍，换头后会在入口再次相遇。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

重复值可以出现两次以上。对数组求和再减去 1 到 n 的总和并不总能得到重复值。

### Python 3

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

## C++ 与 Java 的实现细节

把下标到元素值视为指向下一节点的映射。从零号下标出发，入环节点同时拥有环外与环内前驱，对应重复值。时间 O(n)，空间 O(1)，保持输入不变。

### C++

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

### Java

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

## 本地复核

Python 3 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
