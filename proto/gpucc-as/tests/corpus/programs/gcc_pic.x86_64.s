	.file	"rich.c"
	.text
	.p2align 4
	.type	mix, @function
mix:
.LFB2:
	.cfi_startproc
	movabsq	$-7046029254386353131, %rax
	movq	%rsi, %rcx
	shrq	$7, %rcx
	xorq	%rdi, %rcx
	imulq	%rax, %rcx
	movabsq	$896011011859258473, %rax
	mulq	%rsi
	movq	%rsi, %rax
	movq	%rcx, %rdi
	subq	%rdx, %rax
	salq	$13, %rdi
	shrq	%rax
	xorq	%rcx, %rdi
	addq	%rax, %rdx
	shrq	$19, %rdx
	imulq	$1000003, %rdx, %rdx
	subq	%rdx, %rsi
	leaq	(%rsi,%rdi), %rax
	ret
	.cfi_endproc
.LFE2:
	.size	mix, .-mix
	.p2align 4
	.weak	weak_hook
	.type	weak_hook, @function
weak_hook:
.LFB0:
	.cfi_startproc
	leal	1(%rdi), %eax
	ret
	.cfi_endproc
.LFE0:
	.size	weak_hook, .-weak_hook
	.p2align 4
	.globl	hidden_helper
	.hidden	hidden_helper
	.type	hidden_helper, @function
hidden_helper:
.LFB1:
	.cfi_startproc
	leal	(%rdi,%rdi,2), %eax
	ret
	.cfi_endproc
.LFE1:
	.size	hidden_helper, .-hidden_helper
	.p2align 4
	.globl	atomic_add
	.type	atomic_add, @function
atomic_add:
.LFB3:
	.cfi_startproc
	movq	%rsi, %rax
	lock xaddq	%rax, (%rdi)
	ret
	.cfi_endproc
.LFE3:
	.size	atomic_add, .-atomic_add
	.p2align 4
	.globl	atomic_xchg
	.type	atomic_xchg, @function
atomic_xchg:
.LFB4:
	.cfi_startproc
	movl	%esi, %eax
	xchgl	(%rdi), %eax
	ret
	.cfi_endproc
.LFE4:
	.size	atomic_xchg, .-atomic_xchg
	.p2align 4
	.globl	atomic_cas
	.type	atomic_cas, @function
atomic_cas:
.LFB5:
	.cfi_startproc
	movq	(%rsi), %rax
	lock cmpxchgq	%rdx, (%rdi)
	sete	%dl
	je	.L8
	movq	%rax, (%rsi)
.L8:
	movzbl	%dl, %eax
	ret
	.cfi_endproc
.LFE5:
	.size	atomic_cas, .-atomic_cas
	.p2align 4
	.globl	atomic_or8
	.type	atomic_or8, @function
atomic_or8:
.LFB6:
	.cfi_startproc
	movzbl	(%rdi), %eax
.L10:
	movl	%eax, %ecx
	movl	%eax, %edx
	orl	%esi, %ecx
	lock cmpxchgb	%cl, (%rdi)
	jne	.L10
	movl	%edx, %eax
	ret
	.cfi_endproc
.LFE6:
	.size	atomic_or8, .-atomic_or8
	.p2align 4
	.globl	atomic_and16
	.type	atomic_and16, @function
atomic_and16:
.LFB7:
	.cfi_startproc
	movzwl	(%rdi), %eax
.L14:
	movl	%eax, %edx
	andl	%esi, %edx
	lock cmpxchgw	%dx, (%rdi)
	jne	.L14
	movl	%edx, %eax
	ret
	.cfi_endproc
.LFE7:
	.size	atomic_and16, .-atomic_and16
	.p2align 4
	.globl	atomic_store
	.type	atomic_store, @function
atomic_store:
.LFB8:
	.cfi_startproc
	xchgq	(%rdi), %rsi
	ret
	.cfi_endproc
.LFE8:
	.size	atomic_store, .-atomic_store
	.p2align 4
	.globl	atomic_load
	.type	atomic_load, @function
atomic_load:
.LFB9:
	.cfi_startproc
	movq	(%rdi), %rax
	ret
	.cfi_endproc
.LFE9:
	.size	atomic_load, .-atomic_load
	.p2align 4
	.globl	barrier
	.type	barrier, @function
barrier:
.LFB10:
	.cfi_startproc
	lock orq	$0, (%rsp)
	ret
	.cfi_endproc
.LFE10:
	.size	barrier, .-barrier
	.p2align 4
	.globl	classify
	.type	classify, @function
classify:
.LFB11:
	.cfi_startproc
	cmpl	$9, %edi
	ja	.L21
	leaq	.L23(%rip), %rdx
	movl	%edi, %edi
	movslq	(%rdx,%rdi,4), %rax
	addq	%rdx, %rax
	jmp	*%rax
	.section	.rodata
	.align 4
	.align 4
.L23:
	.long	.L31-.L23
	.long	.L30-.L23
	.long	.L29-.L23
	.long	.L28-.L23
	.long	.L27-.L23
	.long	.L26-.L23
	.long	.L32-.L23
	.long	.L24-.L23
	.long	.L21-.L23
	.long	.L22-.L23
	.text
	.p2align 4,,10
	.p2align 3
.L32:
	movl	$18, %eax
	ret
	.p2align 4,,10
	.p2align 3
.L22:
	movq	external_counter@GOTPCREL(%rip), %rax
	movl	(%rax), %eax
	ret
	.p2align 4,,10
	.p2align 3
.L31:
	movl	$10, %eax
	ret
	.p2align 4,,10
	.p2align 3
.L30:
	movl	$1, %edi
	jmp	external_fn@PLT
	.p2align 4,,10
	.p2align 3
.L29:
	movl	bss_counter(%rip), %eax
	leal	1(%rax), %edx
	movl	%edx, bss_counter(%rip)
	ret
	.p2align 4,,10
	.p2align 3
.L28:
	movq	global_value@GOTPCREL(%rip), %rax
	movl	(%rax), %edx
	leal	0(,%rdx,8), %eax
	subl	%edx, %eax
	ret
	.p2align 4,,10
	.p2align 3
.L27:
	movl	32+table(%rip), %eax
	ret
	.p2align 4,,10
	.p2align 3
.L26:
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	leaq	tls_value@TLSDESC(%rip), %rax
	call	*tls_value@TLSCALL(%rax)
	movl	%fs:(%rax), %eax
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	popq	%rbp
	.cfi_def_cfa 7, 8
	addl	$3, %eax
	ret
	.p2align 4,,10
	.p2align 3
.L24:
	.cfi_restore 6
	movl	$7, %edi
	jmp	weak_hook@PLT
	.p2align 4,,10
	.p2align 3
.L21:
	movl	$-1, %eax
	ret
	.cfi_endproc
.LFE11:
	.size	classify, .-classify
	.section	.rodata.str1.1,"aMS",@progbits,1
.LC0:
	.string	"many"
	.text
	.p2align 4
	.globl	name_of
	.type	name_of, @function
name_of:
.LFB12:
	.cfi_startproc
	leaq	.LC0(%rip), %rax
	cmpl	$3, %edi
	ja	.L36
	movl	%edi, %edi
	leaq	names(%rip), %rax
	movq	(%rax,%rdi,8), %rax
.L36:
	ret
	.cfi_endproc
.LFE12:
	.size	name_of, .-name_of
	.p2align 4
	.globl	walk
	.type	walk, @function
walk:
.LFB13:
	.cfi_startproc
	movq	%rdi, %r8
	movq	%rsi, %rdi
	testq	%r8, %r8
	jne	.L50
	jmp	.L51
	.p2align 4,,10
	.p2align 3
.L59:
	cmpb	$120, 20(%r8)
	je	.L58
	movq	8(%r8), %rax
	movq	(%r8), %r8
	sarq	$3, %rax
	subq	%rax, %rdi
	testq	%r8, %r8
	je	.L51
.L50:
	testb	$-128, 16(%r8)
	je	.L59
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
.L52:
	movq	8(%r8), %rsi
	call	mix
	movq	%rax, %rdi
.L42:
	movq	(%r8), %r8
	testq	%r8, %r8
	je	.L60
.L44:
	testb	$-128, 16(%r8)
	jne	.L52
	cmpb	$120, 20(%r8)
	je	.L61
	movq	8(%r8), %rax
	movq	(%r8), %r8
	sarq	$3, %rax
	subq	%rax, %rdi
	testq	%r8, %r8
	jne	.L44
.L60:
	movq	%rdi, %rax
	popq	%rbp
	.cfi_remember_state
	.cfi_def_cfa 7, 8
	ret
	.p2align 4,,10
	.p2align 3
.L61:
	.cfi_restore_state
	movsbq	24(%r8), %rax
	addq	%rax, %rdi
	jmp	.L42
	.p2align 4,,10
	.p2align 3
.L58:
	.cfi_def_cfa 7, 8
	.cfi_restore 6
	movsbq	24(%r8), %rax
	movq	(%r8), %r8
	addq	%rax, %rdi
	testq	%r8, %r8
	jne	.L50
.L51:
	movq	%rdi, %rax
	ret
	.cfi_endproc
.LFE13:
	.size	walk, .-walk
	.p2align 4
	.globl	sum_array
	.type	sum_array, @function
sum_array:
.LFB14:
	.cfi_startproc
	testq	%rsi, %rsi
	je	.L65
	xorl	%edx, %edx
	xorl	%eax, %eax
	.p2align 5
	.p2align 4
	.p2align 3
.L64:
	movq	(%rdi,%rdx,8), %rcx
	addq	$1, %rdx
	imulq	%rdx, %rcx
	addq	%rcx, %rax
	cmpq	%rsi, %rdx
	jne	.L64
	movq	global_array@GOTPCREL(%rip), %rdx
	addq	16(%rdx), %rax
	ret
	.p2align 4,,10
	.p2align 3
.L65:
	movq	global_array@GOTPCREL(%rip), %rdx
	xorl	%eax, %eax
	addq	16(%rdx), %rax
	ret
	.cfi_endproc
.LFE14:
	.size	sum_array, .-sum_array
	.p2align 4
	.globl	divmod
	.type	divmod, @function
divmod:
.LFB15:
	.cfi_startproc
	movq	%rdi, %rax
	movq	%rsi, %r8
	movl	%edx, %esi
	movl	%ecx, %r9d
	cqto
	idivq	%r8
	leaq	(%rax,%rdx), %rcx
	movl	%esi, %eax
	xorl	%edx, %edx
	divl	%r9d
	leaq	(%rax,%rcx), %rsi
	movl	%edx, %edx
	movq	%rdi, %rax
	subq	%rdx, %rsi
	cqto
	movq	%rdx, %rcx
	mulq	%r8
	imulq	%r8, %rcx
	addq	%rdx, %rcx
	leaq	(%rsi,%rcx), %rax
	ret
	.cfi_endproc
.LFE15:
	.size	divmod, .-divmod
	.p2align 4
	.globl	bits
	.type	bits, @function
bits:
.LFB16:
	.cfi_startproc
	movq	%rdi, %rax
	movl	%esi, %ecx
	movq	%rdi, %rdx
	movl	%edi, %r10d
	orq	$1, %rax
	bswap	%r10d
	bsrq	%rax, %r9
	negl	%ecx
	xorl	%r8d, %r8d
	salq	%cl, %rdx
	movl	%esi, %ecx
	rep bsfq	%rax, %r8
	xorq	$63, %r9
	shrq	%cl, %rdi
	movl	%edx, %eax
	orl	%edi, %eax
	xorl	%r10d, %eax
	xorl	%r9d, %eax
	xorl	%r8d, %eax
	ret
	.cfi_endproc
.LFE16:
	.size	bits, .-bits
	.p2align 4
	.globl	select_min
	.type	select_min, @function
select_min:
.LFB17:
	.cfi_startproc
	cmpl	%edx, %edi
	movl	%esi, %eax
	cmovg	%edx, %edi
	cmpl	%esi, %edi
	cmovle	%edi, %eax
	ret
	.cfi_endproc
.LFE17:
	.size	select_min, .-select_min
	.p2align 4
	.globl	is_between
	.type	is_between, @function
is_between:
.LFB18:
	.cfi_startproc
	movl	%edx, %eax
	cmpl	%esi, %edi
	setnb	%dl
	cmpl	%edi, %eax
	setnb	%al
	movzbl	%al, %eax
	andl	%edx, %eax
	ret
	.cfi_endproc
.LFE18:
	.size	is_between, .-is_between
	.p2align 4
	.globl	fill
	.type	fill, @function
fill:
.LFB19:
	.cfi_startproc
	testq	%rdx, %rdx
	je	.L71
	movsbl	%sil, %esi
	jmp	memset@PLT
	.p2align 4,,10
	.p2align 3
.L71:
	ret
	.cfi_endproc
.LFE19:
	.size	fill, .-fill
	.p2align 4
	.globl	copy_big
	.type	copy_big, @function
copy_big:
.LFB20:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rdi, %rsi
	movq	big_buffer@GOTPCREL(%rip), %rdi
	movl	$4096, %edx
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	call	memcpy@PLT
	leaq	tls_zero@TLSDESC(%rip), %rax
	call	*tls_zero@TLSCALL(%rax)
	addq	$1, %fs:(%rax)
	popq	%rbp
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE20:
	.size	copy_big, .-copy_big
	.section	.rodata.str1.1
.LC1:
	.string	"%s: %ld (%d args) %s\n"
	.text
	.p2align 4
	.globl	report
	.type	report, @function
report:
.LFB21:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	pushq	%r13
	.cfi_offset 13, -24
	movl	%esi, %r13d
	pushq	%r12
	leaq	16(%rbp), %rax
	.cfi_offset 12, -32
	movq	%rdi, %r12
	pushq	%rbx
	subq	$88, %rsp
	.cfi_offset 3, -40
	movq	%rax, -96(%rbp)
	leaq	-80(%rbp), %rax
	movq	%rdx, -64(%rbp)
	movq	%rcx, -56(%rbp)
	movq	%r8, -48(%rbp)
	movq	%r9, -40(%rbp)
	movl	$16, -104(%rbp)
	movq	%rax, -88(%rbp)
	testl	%esi, %esi
	jle	.L79
	movq	%rax, %rdi
	movl	$16, %edx
	leaq	16(%rbp), %rcx
	xorl	%eax, %eax
	xorl	%ebx, %ebx
	jmp	.L78
	.p2align 5
	.p2align 4,,10
	.p2align 3
.L84:
	movl	%edx, %esi
	addl	$1, %eax
	addl	$8, %edx
	addq	(%rdi,%rsi), %rbx
	cmpl	%eax, %r13d
	je	.L76
.L78:
	cmpl	$47, %edx
	jbe	.L84
	.p2align 5
	.p2align 4
	.p2align 3
.L77:
	movq	%rcx, %rdx
	addl	$1, %eax
	addq	$8, %rcx
	addq	(%rdx), %rbx
	cmpl	%eax, %r13d
	jne	.L77
.L76:
	movl	%r13d, %edi
	call	name_of@PLT
	movl	%r13d, %ecx
	movq	%rbx, %rdx
	movq	%r12, %rsi
	movq	%rax, %r8
	leaq	.LC1(%rip), %rdi
	xorl	%eax, %eax
	call	printf@PLT
	addq	$88, %rsp
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%rbp
	.cfi_remember_state
	.cfi_def_cfa 7, 8
	ret
	.p2align 4,,10
	.p2align 3
.L79:
	.cfi_restore_state
	xorl	%ebx, %ebx
	jmp	.L76
	.cfi_endproc
.LFE21:
	.size	report, .-report
	.p2align 4
	.globl	apply
	.type	apply, @function
apply:
.LFB22:
	.cfi_startproc
	movq	%rdi, %rax
	movl	%esi, %edi
	testq	%rax, %rax
	je	.L86
	jmp	*%rax
	.p2align 4,,10
	.p2align 3
.L86:
	jmp	weak_hook@PLT
	.cfi_endproc
.LFE22:
	.size	apply, .-apply
	.p2align 4
	.globl	tail
	.type	tail, @function
tail:
.LFB23:
	.cfi_startproc
	addl	$1, %edi
	jmp	external_fn@PLT
	.cfi_endproc
.LFE23:
	.size	tail, .-tail
	.section	.text.startup,"ax",@progbits
	.p2align 4
	.type	init, @function
init:
.LFB24:
	.cfi_startproc
	movq	global_value@GOTPCREL(%rip), %rax
	movl	$5, bss_counter(%rip)
	movq	%rax, 56+table(%rip)
	ret
	.cfi_endproc
.LFE24:
	.size	init, .-init
	.section	.init_array,"aw"
	.align 8
	.quad	init
	.globl	tls_zero
	.section	.tbss,"awT",@nobits
	.align 8
	.type	tls_zero, @object
	.size	tls_zero, 8
tls_zero:
	.zero	8
	.globl	tls_value
	.section	.tdata,"awT",@progbits
	.align 4
	.type	tls_value, @object
	.size	tls_value, 4
tls_value:
	.long	7
	.globl	big_buffer
	.bss
	.align 32
	.type	big_buffer, @object
	.size	big_buffer, 4096
big_buffer:
	.zero	4096
	.local	bss_counter
	.comm	bss_counter,4,4
	.globl	global_array
	.data
	.align 32
	.type	global_array, @object
	.size	global_array, 32
global_array:
	.quad	-1
	.quad	2
	.quad	-3
	.quad	4
	.globl	global_value
	.align 4
	.type	global_value, @object
	.size	global_value, 4
global_value:
	.long	42
	.section	.rodata.str1.1
.LC2:
	.string	"zero"
.LC3:
	.string	"one"
.LC4:
	.string	"two"
.LC5:
	.string	"three"
	.section	.data.rel.ro.local,"aw"
	.align 32
	.type	names, @object
	.size	names, 32
names:
	.quad	.LC2
	.quad	.LC3
	.quad	.LC4
	.quad	.LC5
	.data
	.align 32
	.type	table, @object
	.size	table, 128
table:
	.quad	1
	.quad	2
	.quad	3
	.quad	5
	.quad	8
	.quad	13
	.zero	80
	.ident	"GCC: (GNU) 16.2.0"
	.section	.note.GNU-stack,"",@progbits
