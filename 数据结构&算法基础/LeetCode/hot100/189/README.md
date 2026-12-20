# 189. 轮转数组

Hot 100 · 第 15 题 · 普通数组

中等 · 算法 · [原题](https://leetcode.cn/problems/rotate-array/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [Python 3 优化实例](../优化实例.md#change-189) · [上一题](../56/README.md) · [下一题](../238/README.md)

在原数组上将所有元素向右轮转 k 位。

**数据范围与要求**　数组长度为 1 到 100,000，元素是有符号 32 位整数。右移量在 0 到 100,000 之间，可超过数组长度。常数额外空间是进阶要求。

Python 3 本次推荐[第三解](extended.py)。与内存击败率最高的版本相比，时间击败率高 3.27 个百分点，内存击败率低 30.65 个百分点。若优先内存，可看[对照解](variant.py)。

C++ 本次推荐[基础解](solution.cpp)。与内存击败率最高的版本相比，时间击败率高 32.18 个百分点，内存击败率低 31.13 个百分点。若优先内存，可看[对照解](alternative.cpp)。

Java 本次推荐[对照解](Alternative.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/rotate-array/submissions/764027491/) | 695/695 | 106 ms | 67.66% | 34.9 MB | 16.53% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/rotate-array/submissions/764235275/) | 695/695 | 27 ms | 96.69% | 34.6 MB | 61.25% |
| [Python 3 · 第三解](extended.py) | [官网通过](https://leetcode.cn/problems/rotate-array/submissions/764237173/) | 695/695 | 4 ms | 99.95% | 34.7 MB | 30.60% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/rotate-array/submissions/764173127/) | 695/695 | 1 ms | 83.22% | 257.4 MB | 27.36% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/rotate-array/submissions/764235295/) | 695/695 | 5 ms | 51.04% | 257.2 MB | 58.49% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/rotate-array/submissions/764173166/) | 695/695 | 4 ms | 98.45% | 263 MB | 34.78% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/rotate-array/submissions/764235318/) | 695/695 | 4 ms | 98.50% | 262.8 MB | 54.26% |

</div>

## 沿下标置换的环搬运元素

将 k 对 n 取模。原位置 i 的元素应移动到 (i+k) mod n。用一个变量携带即将写入的值，同时取走被覆盖的旧值，直到回到起点。

### 手推一例

输入为 `nums = [1,2,3,4,5,6]`，`k = 8`。

原地修改后的 nums `[5,6,1,2,3,4]`。

右移 8 位等价于右移 2 位。下标 0、2、4 组成一条环，1、3、5 组成另一条。只沿第一条环搬运会漏掉一半元素。

### 为什么成立

返回起点的最小正步数为 n/gcd(n,k)。因此共有 gcd(n,k) 个互不相交的环，用连续的这些起点恰好覆盖全部下标。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

n=6、k=2 时有两个环。只从下标 0 出发会遗漏全部奇数位置。k 是 n 的倍数时无需搬运。

### 如何选解法

若要求严格的常数额外空间，选择置换环或三次区间反转。Python 切片可以把逐元素移动交给底层实现，仍会创建临时列表。原列表身份不变与只用常数辅助空间是两个需要分别核对的条件。

### Python 3 · 基础解

```python
from math import gcd


class Solution:
    def rotate(self, nums: list[int], k: int) -> None:
        n = len(nums)
        k %= n
        if not k:
            return
        for start in range(gcd(k, n)):
            i, carry = start, nums[start]
            while True:
                i = (i + k) % n
                nums[i], carry = carry, nums[i]
                if i == start:
                    break
```

## Python 3 · 用两个切片拼出轮转结果

把 k 对数组长度取余，末尾 k 个元素移到开头，其余元素保持原顺序接在后面。对整个切片赋值会更新调用者持有的原数组。时间 O(n)，需要 O(n) 临时空间。若必须只用常数额外空间，改用环状置换。

### Python 3 · 对照解

```python
class Solution:
    def rotate(self, nums: list[int], k: int) -> None:
        k %= len(nums)
        if k:
            nums[:] = nums[-k:] + nums[:-k]
```

## Python 3 · 只暂存较短的一段

先用 k 对 n 取余。右移 k 位与左移 n−k 位等价。若尾段短，先保存并删除尾段，再把它插到开头。若首段短，就取出首段并把它追加到末尾。长段里的元素顺序始终不变，每段内部也没有翻转。时间 O(n)，显式切片的辅助空间 O(min(k,n−k))。列表底层扩容时可能重新分配 O(n) 个槽位，不能把它当作严格的常数空间解法。

### Python 3 · 第三解

```python
class Solution:
    def rotate(self, nums, k):
        n = len(nums)
        k %= n
        if not k:
            return
        if k <= n - k:
            tail = nums[-k:]
            del nums[-k:]
            nums[:0] = tail
        else:
            cut = n - k
            head = nums[:cut]
            del nums[:cut]
            nums.extend(head)
```

## C++ 与 Java 的实现细节

先对长度取模。C++ 调用标准库旋转算法，Java 用三次反转保持两段内部的相对顺序。时间 O(n)，空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    void rotate(vector<int>& nums, int k) {
        k %= nums.size();
        if (k) std::rotate(nums.begin(), nums.end() - k, nums.end());
    }
};
```

## C++ · 三次区间反转实现右移

将数组分成前段 A 和长度为 k 的后段 B。先整体反转得到逆序的 B 与逆序的 A，再分别反转两段，就恢复了段内相对顺序。时间 O(n)，辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    void rotate(vector<int>& nums, int k) {
        if (nums.empty()) return;
        k %= nums.size();
        if (k == 0) return;
        reverse(nums.begin(), nums.end());
        reverse(nums.begin(), nums.begin() + k);
        reverse(nums.begin() + k, nums.end());
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    private void reverse(int[] a, int i, int j) {
        while (i < j) {
            int t = a[i];
            a[i++] = a[j];
            a[j--] = t;
        }
    }
    public void rotate(int[] nums, int k) {
        k %= nums.length;
        if (k == 0)
            return;
        reverse(nums, 0, nums.length - 1);
        reverse(nums, 0, k - 1);
        reverse(nums, k, nums.length - 1);
    }
}
```

## Java · 让每个数顺着置换环只移动一次

下标 i 对应的新位置为 (i+k) mod n。用一个临时变量沿环传递被覆盖的元素，回到起点后改从下一个起点出发。各环对应模 gcd(n,k) 的不同余数，因此总写入次数达到 n 时正好处理完全部环。时间 O(n)，辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public void rotate(int[] nums, int k) {
        int n = nums.length;
        k %= n;
        if (k == 0) return;
        int moved = 0;
        for (int start = 0; moved < n; start++) {
            int i = start, v = nums[start];
            do {
                i += k;
                if (i >= n) i -= n;
                int previous = nums[i];
                nums[i] = v;
                v = previous;
                ++moved;
            } while (i != start);
        }
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、Python 3 · 第三解 通过 2 + 45 组、C++ · 基础解 通过 2 + 10 组、C++ · 对照解 通过 2 + 10 组、Java · 基础解 通过 2 + 10 组、Java · 对照解 通过 2 + 10 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 700 组输入用于[专项测试](../check_ordered.py)。在 Hot 100 目录运行 `python3 -B check_ordered.py --only 189` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
